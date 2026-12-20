# 2026-12-20．I13 BlackBear INT8 解碼的 FP16 注意力投影

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D126](../decisions.md)

## 對照與目的

接續 `5900ea8`。[D125](2026-12-20-blackbear-int8-idle.md) 回查四趟原速結果，每趟最慢的 11 次暫定字幕，中位數有 18 至 19 次單列解碼。[D122](2026-12-20-blackbear-int8-stages.md) 的 INT8 單列派送中，注意力投影每步平均 1.468 ms，占 20.43%。這次維持 INT8 MLP、FP32 詞表與預填，只在單列解碼時把注意力 Q、K、V 和輸出投影的權重改成 FP16 讀取。先核對是否改變選字，通過才比較交付。

## 實作與選擇

- A 為既有每 32 個權重共用尺度的 INT8 MLP，B 在相同設定上額外保留一份 FP16 注意力投影矩陣。兩組使用 TensorOps。聲學模型、文字嵌入、完整預填、詞表與 K/V 快取都維持 FP32。關閉前綴重用、K/V 預取、Split-K、GPU 選字與 D123 的 FP16 詞表。未回退 CPU。
- [運算圖](../../crates/runtime/src/graph.rs)按 22 個注意力層的 Q、K、V、O 順序收集 88 份緩衝區。[打包程式](../../crates/runtime/src/ops/half_attention.rs)先核對建議工作集，再用一個命令緩衝區和共用的非有限值旗標轉換。核對原始緩衝區無重複、元素數與額外配置量。Q 矩陣為 1,536 × 2,048，K 和 V 各為 1,536 × 256，O 為 2,048 × 1,536。共 155,713,536 個權重，FP16 副本長度合計 311,427,072 位元組，恰為 297 MiB。程序峰值另量。
- [Metal 派送](../../crates/runtime/src/ops/metal.rs)以單一 ID 的嵌入為起點。每個命令從第一層 Q 重新計數，按形狀與原始權重位址確認投影順序。沿用 [D123 的 Metal 核心](../../crates/runtime/src/ops/half_head.metal)，讀入四個 FP16 權重後先還原成 FP32，點積與 SIMD 歸約的次序和原來相同。新增輸出位移，讓 K 與 V 從 `past × 256` 開始寫。D123 的詞表路徑仍從零寫入。
- [逐步核對](../../crates/runtime/src/blackbear/half_head_bench.rs)沿用 D123 的回放程序。兩組各自選字，保留第一趟的 ID 在記憶體中以定位首個差異。逐筆核對 D117 的輸入、首組分數、ID 序列、暫定與已確認字幕摘要、聲學列數與步數。每次更新有 45 次聲學和 210 次解碼 TensorOps 派送。每步單列都有 87 次 INT8 投影，僅 B 另有 88 次 FP16 注意力投影。
- 正式 CLI、MCP 與預設推論維持原設定。只有測試及 `blackbear-validation` 建置包含本實驗。[離線範例](../../crates/cli/examples/blackbear_stream.rs)的 `--half-attention` 要求 `--trial paced-once --tensor-ops --int8-mlp`，禁止和詞表變體、前綴重用、K/V 預取或分項計時並用。移除該旗標即可回到 A。
- [計時驗證](../../tools/reference/blackbear_profile.py)逐筆查核實際派送與音訊時鐘。[配對報表](../../tools/reference/blackbear_paced.py)檢查四個程序依序執行，分辨兩組都使用 INT8 的對照。除了找出各趟落在 P95 的事件，也固定列出兩個短末包的等待與處理時間，避免排名改變時比較到不同事件。

## 正確性

| 驗收 | 案例 | 實測 | 判定 |
|---|---|---|---|
| V06 合成矩陣 | 四種投影，K/V 前方預留三列、後方預留四個數值 | 與先依已知捨入值展開成 FP32 再投影的結果完全相同，未改到寫入範圍外的資料。共用轉換核心也通過 D123 非有限值測試 | 通過 |
| V06 慢更新 | 八段混講從第一包重建 17 個位置，A1、B1、B2、A2 | 各趟 74 筆、821 步、64,989 次 INT8 投影，B 每趟另有 65,736 次 FP16 注意力投影。逐步選字與字幕均一致 | 通過 |
| V06 完整語料 | 國語、臺語、混講共 30 段，各跑 A 和 B 至結尾 | 各 240 筆、2,009 步、153,903 次 INT8 投影，B 另有 155,672 次 FP16 注意力投影。輸入、首組分數、ID 與字幕均符合 D117 | 通過 |
| V06 整合 | [九案整段、增量與重播](../../crates/runtime/src/blackbear/tests.rs)，另核對長音檔 | 27 組共 107 筆、887 步，67,860 次 INT8 與 68,640 次 FP16 注意力投影。與 D114 及 D122 的 Metal 4 紀錄核對 ID、字幕、步數、分窗和長音檔文字均一致 | 通過 |

[D122](2026-12-20-blackbear-int8-stages.md) 檢查出 155,689,755 個注意力權重轉成 FP16 再還原時位元會改變。本次的逐步驗證涵蓋這批輸入的選字，未核對後續每一步所有分數的位元，也沒有驗證其他語料的辨識品質。

## 固定位置的逐步解碼

各趟重新載入模型，聲音連續送入，保留呼叫邊界計時。只統計選定位置的 17 次預填與 303 次單列。以下是每次呼叫的平均毫秒數。主機呼叫包含 GPU，不重複相加。

| 次序 | 預填 GPU | 單列 GPU | 單列呼叫 | 選定位置 FP16 注意力投影次數 |
|---|---:|---:|---:|---:|
| A1 | 29.9724 | 6.6702 | 7.1593 | 0 |
| B1 | 29.9986 | 6.1264 | 6.6226 | 26,664 |
| B2 | 29.9853 | 6.1006 | 6.5928 | 26,664 |
| A2 | 30.0339 | 6.6273 | 7.0317 | 0 |

單列 GPU 兩方向每步分別少 0.5438 和 0.5267 ms（8.15% 和 7.95%）。單列呼叫少 0.5367 和 0.4389 ms（7.50% 和 6.24%）。此表只用來定位，原速驗收另跑。

## 原速交付

每趟從音訊應到時刻算到字幕可用，包含等待上一筆完成的時間。30 段依相同順序播放，錄音之間不重設時鐘。四個獨立程序使用相同執行檔。每趟核對 210 筆暫定、30 筆結尾，四趟 960 筆的字幕、步數、聲學列數均符合 D114。A、B 每趟都有 153,903 次 INT8 MLP 投影，B 另有 155,672 次 FP16 注意力投影。無 FP16 詞表替換或前綴重用。

### V09 延遲與門檻

單位為 ms。處理從本次開始算到返回，等待從應到時刻算到本次開始。三項 P95 各自排序，不能相加。逾時指暫定交付超過 640 ms。

| 次序 | 暫定處理 P95 | 暫定等待 P95 | 暫定交付 P95 | 逾時筆數 | 結尾處理 P95 | 結尾等待 P95 | 結尾交付 P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | 221.66 | 5.03 | 224.87 | 0 | 363.50 | 154.09 | 407.66 |
| B1 | 208.47 | 5.03 | 213.50 | 0 | 335.82 | 140.71 | 401.22 |
| B2 | 213.19 | 5.03 | 216.01 | 0 | 359.12 | 156.43 | 412.23 |
| A2 | 216.31 | 5.03 | 221.10 | 0 | 379.40 | 144.72 | 423.20 |

以同方向 A 減 B，正值為節省。兩方向都須超過 A1 與 A2 的絕對差，暫定逾時筆數也不能增加。P95 與節省由奈秒原值計算後才捨入。

| 交付 | 對照波動 ms | A1 減 B1 ms | 正序 % | A2 減 B2 ms | 反序 % | 判定 |
|---|---:|---:|---:|---:|---:|---|
| 暫定 | 3.77 | 11.38 | 5.06 | 5.09 | 2.30 | 通過 |
| 結尾 | 15.53 | 6.44 | 1.58 | 10.96 | 2.59 | 未達 |

暫定交付 P95 兩方向分別少 5.06% 和 2.30%，840 筆都在 640 ms 內。各趟暫定 P95 未落在相同事件。結尾交付 P95 兩方向都下降，幅度都在對照波動內。四趟最多有一筆後續更新等待。依 [V06](../validation.md) 保留為驗證選項，不調整預設值。

### 載入、記憶體與整批處理

模型建立包含權重上傳與打包。下表最後三欄是 240 筆時間的加總，不含等待音訊。處理合計包含 GPU 與主機作業。

| 次序 | 核對快照 ms | 模型 ms | 工作階段 ms | 峰值 MiB | 聲學 GPU 秒 | 解碼 GPU 秒 | 處理合計秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | 1873.63 | 767.38 | 13.85 | 7739.49 | 8.029 | 19.866 | 31.336 |
| B1 | 3238.78 | 1054.45 | 57.23 | 8028.68 | 7.965 | 19.027 | 30.308 |
| B2 | 1843.02 | 581.38 | 14.63 | 8035.27 | 8.121 | 18.962 | 31.017 |
| A2 | 2273.67 | 589.25 | 13.22 | 7738.41 | 7.931 | 19.579 | 30.738 |

B 的記憶體峰值分別多 289.19 與 296.86 MiB。模型建立時間一趟增加、一趟減少，無法由這四次推算固定打包成本。解碼 GPU 兩方向各省 0.839 與 0.617 秒，整批處理時間正序少 1.028 秒、反序卻多 0.279 秒。反序中聲學 GPU 多用約 0.19 秒，解碼命令編碼多用約 0.18 秒，提交至完成扣掉 GPU 後又多約 0.21 秒。這些是量到的時間差，無法確認主機負載或排程的具體原因。

### 結尾的阻塞與處理

固定查看 `mixed-03`（33 ms）與 `mixed-04`（1 ms）。表內時間為 ms。上一筆暫定的交付延遲減掉末包間隔，若仍為正，就是這一筆必須等的時間。

| 末包間隔 | 次序 | 上筆暫定交付 | 等上筆完成 | 末包處理 | 末包交付 |
|---|---|---:|---:|---:|---:|
| 33 | A1 | 237.52 | 204.52 | 315.46 | 519.99 |
| 33 | B1 | 173.70 | 140.70 | 303.78 | 444.49 |
| 33 | B2 | 193.35 | 160.35 | 293.50 | 453.86 |
| 33 | A2 | 177.72 | 144.72 | 315.95 | 460.67 |
| 1 | A1 | 155.09 | 154.09 | 253.57 | 407.66 |
| 1 | B1 | 155.67 | 154.67 | 246.55 | 401.22 |
| 1 | B2 | 157.42 | 156.42 | 255.80 | 412.23 |
| 1 | A2 | 169.23 | 168.23 | 254.96 | 423.20 |

四趟結尾 P95 都是 1 ms 末包。正序時，B1 的末包處理少 7.02 ms，多等上一筆 0.58 ms。反序時，B2 少等上一筆 11.81 ms，末包處理本身卻多花 0.84 ms。兩個方向省下的時間來自不同階段。

下表從報表的 `candidates.half_attention.at_p95.final` 取同一筆的解碼命令時間。編碼指主機建立與記錄 Metal 命令，與聲學編碼分開。提交至完成的計時包含 GPU，以下扣掉 GPU 避免重複加總。

| 次序 | 解碼 GPU | 命令編碼 | 提交至完成扣除 GPU |
|---|---:|---:|---:|
| A1 | 229.32 | 5.41 | 8.99 |
| B1 | 219.67 | 7.33 | 10.05 |
| B2 | 213.94 | 18.70 | 9.38 |
| A2 | 232.70 | 5.17 | 8.89 |

反序時解碼 GPU 少 18.75 ms，命令編碼多 13.53 ms，命令外的處理又多 5.32 ms。33 ms 末包兩趟處理分別省 11.68 和 22.45 ms，等待上一筆的差值卻是少等 63.82 和多等 15.63 ms。只看 GPU 會漏掉兩類不同的變動。

### 逐筆配對

以下為定位用的分組。每趟的暫定共 210 筆，步數包含預填。筆數欄以處理時間縮短計，節省是同組所有暫定處理時間的加總差，單位為 ms。

| 暫定分組 | 每趟筆數 | 正序變快 | 正序節省 | 反序變快 | 反序節省 |
|---|---:|---:|---:|---:|---:|
| 僅預填 | 32 | 17 | -23.65 | 11 | -258.90 |
| 2–8 步 | 96 | 54 | 105.30 | 46 | -66.61 |
| 至少 9 步 | 82 | 51 | 616.76 | 45 | 60.55 |

另按相同錄音和位置比對 D121 的 17 筆慢更新，正反序各有 15 和 13 筆解碼 GPU 變快，平均省 11.86 和 8.94 ms。實際提早交付的有 12 和 10 筆，平均省 14.81 和 10.19 ms。30 筆結尾正序有 25 筆提早，反序只有 15 筆。只預填的 32 筆沒有使用 FP16 注意力投影，處理時間仍有明顯波動。分組差異不能全部歸因於換用 FP16。

## 重跑方式

由專案根目錄執行。實測 Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、Python 3.15.3。依 [D122](2026-12-20-blackbear-int8-stages.md#重跑方式) 和 [D123](2026-12-20-blackbear-half-head.md#重跑方式) 準備已授權快照、D114 參考與原速紀錄、D117 完整預填檔、D121 位置清單及整合測試資料。16 kHz 單聲道 PCM16 共 144.91 秒，暫定上限 160 步，結尾上限 448 步，無熱詞與自訂提示。

模型版本 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式版本 `504dd66659859d184ad48d6aa502c74898298830`。模型、原始音訊、逐筆計時及執行檔留在忽略目錄。以下帶時間的路徑為這次輸出，重跑時使用當次列印的檔名。

| 本次使用的檔案 | SHA-256 |
|---|---|
| D114 語音參考清單 | `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763` |
| D117 完整預填 | `4f98403d84294707314a6bd4f70ab88e8cb7872ff8b189a2cb7ed312d825a7c2` |
| D121 位置清單 | `baaf82806b9e5c49c2e5d7390ea051cbf4c56d43a7255ddb851d1b7a868f9dbe` |
| 正確性測試執行檔 | `a942ccc166f67420050609cebf992225e4b43731b5150ea712c3235734a1cdfa` |
| 四趟原速執行檔 | `0fe2335d4315559389016563c3808fdc5b1be7eb311b4ccaf84481ead0b89931` |

### 先驗證選字與實際派送

依序執行。若有任何差異，查看第一個不同位置，停止後續速度比較。下列 Cargo 參數沿用到最後的回歸檢查。

```sh
mkdir -p .local/d126
set -- --release --locked --offline --config "build.build-dir=\"$PWD/.local/d126/build\"" \
  --target-dir .local/d126/target
(
  set -e
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  export BLACKBEAR_TAIL_POSITIONS="$PWD/.local/d121/paced-1797693636/tail-positions.json"
  export BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2"
  for test in ops::metal::half_head::half_head_matches_rounded_fp32 \
              ops::metal::half_attention::projections_and_kv_offsets \
              blackbear::decode_bench::half_head_bench::attention_partials \
              blackbear::decode_bench::half_head_bench::attention_corpus \
              blackbear::tests::half_attention_parity; do
    cargo test "$@" -p openformosa-rs-runtime --lib "$test" -- --ignored --exact --nocapture
  done
)
```

以下重算固定位置及完整回放的步數和派送，列出每趟預填 GPU、單列 GPU 與單列呼叫的平均毫秒數。

```sh
python3 -B - .local/d126/attention-partials-1797744243697.jsonl .local/d126/attention-corpus-1797744289991.jsonl <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

for path, order in zip(sys.argv[1:], ([False, True, True, False], [False, True])):
    header, *rows = map(json.loads, Path(path).read_bytes().splitlines())
    assert header["order"] == order and header["int8_mlp"] and header["tensor_ops"]
    targets = set(map(tuple, header["positions"]))
    assert len(targets) == (17 if len(order) == 4 else 0)
    for slot, half in enumerate(order):
        history = [r for r in rows if r["slot"] == slot]
        assert all(not r["differences"] and r["first_changed_id_index"] is None
                   and r["half_attention"] is half and not r["half_head"] and r["head_calls"] == 0
                   and r["int8_calls"] == 87*(r["signature"]["steps"]-1)
                   and r["attention_calls"] == 88*half*(r["signature"]["steps"]-1)
                   for r in history)
        steps = sum(r["signature"]["steps"] for r in history)
        assert (len(history), steps) == ((74, 821) if targets else (240, 2009))
        print(slot, len(history), steps, sum(r["int8_calls"] for r in history),
              sum(r["attention_calls"] for r in history))
        if targets:
            chosen = [r for r in history if (r["name"], r["index"]) in targets]
            tokens = [c for r in chosen for c in r["calls"][1:]]
            assert (len(chosen), len(tokens)) == (17, 303)
            print("ms", round(mean(r["calls"][0]["gpu_ms"] for r in chosen), 4),
                  round(mean(c["gpu_ms"] for c in tokens), 4),
                  round(mean(c["wall_ms"] for c in tokens), 4))
PY
```

另比對 D114、D122 的整合紀錄。只輸出彙總數據。

```sh
python3 -B - <<'PY'
import json
from pathlib import Path

folder = Path(".local/ice-release-v2")
def read(tag, kind, stamp):
    rows = map(json.loads, (folder / f"{tag}{kind}-{stamp}.jsonl").read_bytes().splitlines())
    return [r for r in rows if r["device"] == "metal4"]

for kind in ("native", "long"):
    trial = read("half-attention-", kind, 1797744348)
    assert len(trial) == (27 if kind == "native" else 1)
    for tag, stamp in (("", 1797682754), ("int8-mlp-", 1797739894)):
        for a, b in zip(read(tag, kind, stamp), trial, strict=True):
            keys = ("observed", "text", "pcm_sha256", "spans") if kind == "long" else (
                "observed", "name", "mode", "text", "ids", "state", "decoder", "captions", "sizes")
            assert a["ok"] and b["ok"] and all(a[k] == b[k] for k in keys)
            for x, y in zip(a.get("events", []), b.get("events", []), strict=True):
                assert all(x[k] == y[k] for k in ("steps", "committed", "partial"))
    events = [e for r in trial for e in r.get("events", [])]
    print(kind, len(trial), len(events), sum(e["steps"] for e in events),
          sum(e["int8_mlp_calls"] for e in events), sum(e["half_attention_calls"] for e in events))
PY
```

### 原速回放

每趟獨立啟動，約需 10 分鐘完成四趟。關閉逐步計時，以連續時鐘涵蓋 30 段。本次目錄為 `.local/d126/paced-1797744387`。

```sh
cargo build "$@" -p openformosa-rs --example blackbear_stream --features blackbear-validation
(
  set -e
  dir=".local/d126/paced-$(date +%s)"
  mkdir "$dir"
  echo "$dir"
  for pass in a1 b1 b2 a2; do
    set -- --model .local/blackbear-full-fb9e3fb --audio .local/ice-speech/audio-check \
      --reference .local/ice-speech/reference.json --trial paced-once --tensor-ops --int8-mlp
    case "$pass" in
      b*) set -- "$@" --half-attention ;;
    esac
    .local/d126/target/release/examples/blackbear_stream "$@" --output "$dir/$pass.jsonl"
    python3 -B tools/reference/blackbear_profile.py --reference .local/ice-speech/reference.json \
      "$dir/$pass.jsonl" > "$dir/$pass-report.json"
  done
  python3 -B tools/reference/blackbear_paced.py --reference .local/ice-speech/reference.json \
    --baseline .local/d114/baseline.jsonl --half-attention "$dir" > "$dir/comparison.json"
  cat "$dir/comparison.json"
)
```

### 相同事件的差異

先以原速報表核對四趟，再從相同錄音、相同位置比較只預填的暫定、D121 的 17 筆暫定和全部結尾。這項事後分析僅用來解釋差異。每組依序列出解碼 GPU、處理時間、交付延遲的改善筆數與平均節省毫秒。

```sh
python3 -B - .local/d126/paced-1797744387 .local/d121/paced-1797693636/tail-positions.json <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean
sys.path.insert(0, "tools")
from reference.blackbear_paced import read
root = Path(sys.argv[1])
selected = set(map(tuple, json.loads(Path(sys.argv[2]).read_bytes())))
for turn in ("1", "2"):
    a, b = [read(root / f"{group}{turn}.jsonl")[1] for group in ("a", "b")]
    groups = {"prefill": [], "selected": [], "final": []}
    for x, y in zip(a, b, strict=True):
        assert x["name"] == y["name"]
        for i, (e, f) in enumerate(zip(x["events"], y["events"], strict=True)):
            assert e["steps"] == f["steps"]
            if i == len(x["events"])-1:
                group = "final"
            elif (x["name"], i) in selected:
                group = "selected"
            elif e["steps"] == 1:
                group = "prefill"
            else:
                continue
            gpu = e["decoder"]["gpu_ms"] - f["decoder"]["gpu_ms"]
            service = ((e["end_ns"]-e["start_ns"]) - (f["end_ns"]-f["start_ns"]))/1e6
            delivery = ((e["end_ns"]-e["due_ns"]) - (f["end_ns"]-f["due_ns"]))/1e6
            groups[group].append((gpu, service, delivery))
    for group, samples in groups.items():
        print(turn, group, len(samples), [(sum(x > 0 for x in values), round(mean(values), 2))
                                           for values in zip(*samples)])
PY
```

### 回歸檢查

沿用上方的 Cargo 參數。另以 D118 的六個本機輸入驗證共用的時間切分，D119 至 D126 依各自紀錄重算。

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

D123 共用核心的四趟慢更新回歸另存於 `.local/d123/head-partials-1797745059980.jsonl`，296 筆全部相符。一般和開啟 `blackbear-validation` 的 Rust 工作區測試各 261 項通過、85 項略過。完整功能含 OCR 為 271 項通過、94 項略過。上方的六項 Metal 與模型測試是另行指定執行，皆通過。

Python 114 項通過，包含 [D126 派送、兩個末包與錯誤設定測試](../../tools/test_blackbear_paced.py)。D118 至 D125 的既有分析與 D126 的四份單趟報表和總表均重算相符。格式、56 份文件的追蹤與連結、178 個套件授權及 409 個公開檔案檢查通過。Clippy 只有 [batch.rs 既有警告](../../crates/runtime/src/graph/batch.rs#L171)。

## 留給下一位

只在單台 M5 Max 測試，未量測其他晶片、小記憶體裝置、麥克風長時間串流與多用戶。正式服務沒有額外的 FP16 副本。沒有證據顯示 D123 和 D126 合併後仍能保留選字或讓延遲等比例下降。

先追查 1 ms 末包的命令編碼。沿用 [D124](2026-12-20-blackbear-head-windows.md) 同一模型切換投影的做法，將額外保留 297 MiB 但仍讀 FP32 的對照，和實際讀取 FP16 的設定配對。固定 FP32 詞表、INT8 MLP 和相同歷史，重建兩個短末包與前一筆暫定，逐步拆分主機建立命令、記錄各層派送、提交到 GPU 啟動、GPU 執行與返回。保留無額外分項計時的對照，避免量測本身改變主機時間。

若編碼差異可重現，先縮小到特定階段。若沒有穩定差異，記下重跑波動，評估下一個獨立候選。任何設定均須確認完整 30 段逐步選字、兩方向交付和記憶體成本。
