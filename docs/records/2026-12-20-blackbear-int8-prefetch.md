# 2026-12-20．I13 BlackBear 單列 INT8 解碼與 K/V 預取

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D129](../decisions.md)

## 對照與目的

從 `6ae961d` 接續。[D115](2026-12-19-blackbear-stages.md) 在 FP32 的固定位置預取八個 K/V 位置有改善，30 段連送時結果不穩定。[D122](2026-12-20-blackbear-int8-stages.md) 開啟 INT8 後，單列注意力核心在兩輪分項計時平均用 0.832 和 0.885 ms。本次固定 [D128](2026-12-20-blackbear-fused-mlp.md) 的 A，單獨測試 K/V 預取能否縮短逐步解碼和原速交付。

## 實作與選擇

- A 和 B 使用同一份驗證執行檔。兩者的 [Metal 後端](../../crates/runtime/src/ops/metal.rs)都編譯 `attention` 及 [`ahead_8`](../../crates/runtime/src/ops/kv_prefetch.metal)。A 用原本的注意力核心。B 每組先算八個位置的分數並取值，再依原順序更新線上 softmax，不足八個位置時逐個處理。兩邊都不增加權重副本。
- [模型入口](../../crates/runtime/src/blackbear/mod.rs)限測試或 `blackbear-validation` 使用。兩組固定 TensorOps 和每組 32 個權重的 INT8 MLP，維持分開派送、完整 FP32 預填、FP32 注意力投影與詞表。關閉前綴重用、Split-K、GPU 選字和 CPU 回退。量化與解除量化的方式相同。
- [派送條件](../../crates/runtime/src/ops/metal.rs)區分 D115 的任意單列與 D129 的單一 ID。D129 只在 `Embed` 對一個 ID 開啟 INT8 之後才改用預取，單列聲學向量不會觸發。兩組每步單列都應有 87 次 INT8 投影、469 次派送。B 的 22 層注意力只替換核心。逐次派送計數限測試建置，原速另保留每筆 INT8 與預取次數。
- [選字驗證](../../crates/runtime/src/blackbear/half_head_bench.rs)從首包重建歷史，對照 D117 的完整預填摘要與同輪 A 的 ID。任一差異就停止。原速使用 [`blackbear_stream`](../../crates/cli/examples/blackbear_stream.rs) 的 `--trial paced-once --tensor-ops --int8-mlp`，B 加 `--int8-prefetch`。此選項不能搭配分項計時、FP16、合併派送或 D115 的 `--prefetch-kv`。正式 CLI 與 MCP 不變。
- [逐筆驗證](../../tools/reference/blackbear_profile.py)依步數核對預取次數。[配對報表](../../tools/reference/blackbear_paced.py)核對 45 次聲學與 210 次解碼 TensorOps 派送、相同選項與輸出，依暫定解碼步數與結尾分組。沿用[事先寫下的門檻](../validation.md)，暫定、結尾的交付 P95 在正反序都要縮短，且節省各自超過對照重跑差。暫定超過 640 ms 的筆數也不能增加。

## 正確性與工作量

| 驗收 | 對照 | 實測 | 判定 |
|---|---|---|---|
| V06 [合成注意力](../../crates/runtime/src/ops/decode_probe.rs) | 1 至 17、整組邊界及最長 8,192，共 30 種 K/V 長度 | 每種 2,048 個 FP32 輸出全部有限且逐位元相同。單列無 ID 的控制組沒有預取 | 通過 |
| V06 慢更新 | D121 的 8 段混講，重建 17 個位置與歷史，順序 A、B、B、A | 每趟 74 筆、821 步、64,989 次 INT8 投影、350,343 次單列派送。B 每趟預取 16,434 次 | 通過 |
| V06 完整語料 | 30 段國語、臺語與混講，A、B 各一趟 | 每趟 240 筆、2,009 步，含 1,769 次單列、153,903 次 INT8 投影、829,661 次單列派送。A 預取 0 次，B 為 38,918 次。輸入、首組分數、ID、字幕與步數一致 | 通過 |
| V06 [整合案例](../../crates/runtime/src/blackbear/tests.rs) | 9 案各跑整段、增量、重播，另跑長音檔 | 27 組共 107 筆、887 步，67,860 次 INT8 投影、17,160 次預取、365,820 次單列派送。對照 D114、D122 的 Metal 4 結果，ID、字幕、長音檔分窗與文字一致 | 通過 |

合成測試直接設定 ID 解碼狀態以測試注意力，完整回放由實際運算圖觸發。整段推論核對每步選字，沒有逐一比對首步之後的所有分數。

## 17 個固定位置的解碼時間

每趟取 17 次預填和 303 次單列呼叫的平均毫秒。主機呼叫包含命令編碼、提交至返回與其他處理，提交至返回已含 GPU。此處連送歷史音訊，不等待錄音時鐘。

| 次序 | 預填 GPU | 單列命令編碼 | 單列 GPU | 單列提交至返回 | 單列主機呼叫 |
|---|---:|---:|---:|---:|---:|
| A1 | 30.3111 | 0.3027 | 7.2258 | 7.8815 | 8.2491 |
| B1 | 30.3345 | 0.3200 | 6.6943 | 7.3938 | 7.7940 |
| B2 | 31.1543 | 0.2735 | 6.5883 | 7.3508 | 7.6949 |
| A2 | 30.1107 | 0.1802 | 6.6847 | 7.0039 | 7.2448 |

單列 GPU 正反序分別省 0.5315、0.0964 ms，均小於 A 重跑差 0.5411 ms。正序主機呼叫快 0.4552 ms，反序慢 0.4501 ms。反序提交至返回扣掉 GPU 後，B2 比 A2 多 0.4433 ms，另有命令編碼增加 0.0933 ms。這些時間無法區分排程和返回成本。

以下以預填列數加上當前第幾個單列步驟計算 K/V 長度，從 1 起算，包含當前位置。數值為整個單列步驟的 GPU 平均毫秒。

| K/V 長度 | 每趟步數 | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|---:|
| 64–95 | 126 | 7.2360 | 6.7229 | 6.5186 | 6.5820 |
| 96–127 | 153 | 7.2265 | 6.6472 | 6.6154 | 6.7288 |
| 128–159 | 24 | 7.1686 | 6.8454 | 6.7809 | 6.9430 |

實際只覆蓋 65 至 145 個位置。三組都在反序縮小差距，且最長一組只有 24 步。這裡沒有量到更長上下文的效能，也不能從分組結果推定切換長度。

首次連送的 A 兩趟單列 GPU 相差 0.5411 ms，已大於兩個方向的改善。因此在四趟原速結束後，用相同測試執行檔再跑一次 17 個位置的 A、B、B、A，單獨列為複測。原速門檻、樣本及判定方式不變。

### 原速結束後的連送複測

第二次依原順序重建，同樣每趟 74 筆的工作量和選字相符。A 的單列 GPU 重跑差縮小到 0.0011 ms。下表的三組長度同樣各有 126、153 和 24 步，單位皆為 ms。

| 次序 | 單列主機呼叫 | 單列 GPU | 64–95 | 96–127 | 128–159 |
|---|---:|---:|---:|---:|---:|
| A1 | 7.0773 | 6.6203 | 6.5046 | 6.6742 | 6.8837 |
| B1 | 6.5986 | 6.1049 | 6.1053 | 6.0992 | 6.1386 |
| B2 | 6.5484 | 6.0777 | 6.0697 | 6.0790 | 6.1118 |
| A2 | 7.0799 | 6.6213 | 6.5031 | 6.6732 | 6.9114 |

複測單列 GPU 正反序省 0.5154、0.5436 ms（7.79%、8.21%），主機呼叫省 0.4787、0.5315 ms。這次較長的組別省時較多，第一次量測沒有相同趨勢。兩次使用同一批混講位置，不能視為新增的獨立樣本。

## 30 段原速交付

四個獨立程序依序執行，錄音之間不重設時鐘。每趟 210 筆暫定、30 筆結尾，合計 2,009 步。960 筆的字幕、步數與聲學列數都符合 D114，無一筆超過 640 ms。每趟都有 153,903 次 INT8 投影，A 不預取，B 預取 38,918 次，無 FP16、合併或前綴重用。

交付以音訊應到時刻起算，包含前一筆尚未完成的時間。每趟各自排序，暫定取第 200 筆，結尾取第 29 筆。下表用毫秒呈現，以未四捨五入的奈秒判定，正值表示 B 較快。

| V06 驗收 | A1 | B1 | B2 | A2 | 正序節省 | 反序節省 | A 重跑差 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 暫定交付 P95 | 204.41 | 189.18 | 195.10 | 198.64 | 15.23 | 3.54 | 5.77 | 未達 |
| 結尾交付 P95 | 401.40 | 376.61 | 365.81 | 407.39 | 24.79 | 41.58 | 5.99 | 通過 |

**暫定交付**正反序各省 7.45%、1.78%，反序低於對照波動。四趟落在 P95 的位置都不同，解碼步數依序為 19、14、20、12。另固定 D121 的 17 個位置，正反序分別有 15 和 14 筆更早交付，平均省 16.84、6.56 ms。這些位置的解碼 GPU 平均各省 13.36、8.26 ms。固定位置的平均值不取代全部 210 筆的 P95。

**結尾交付**正反序各省 6.18%、10.21%。四趟 P95 都是同一段混講的 1 ms 末包，皆為 30 步。正序省 24.79 ms，其中等前一筆少 7.30 ms，本筆處理少 17.49 ms。反序省 41.58 ms，其中等前一筆少 19.02 ms，本筆處理少 22.56 ms。下表 GPU 已包含在本筆處理內。

| 1 ms 末包 | 等前一筆 | 本筆處理 | 其中解碼 GPU | 交付 |
|---|---:|---:|---:|---:|
| A1 | 154.79 | 246.60 | 229.57 | 401.40 |
| B1 | 147.49 | 229.11 | 208.37 | 376.61 |
| B2 | 139.50 | 226.31 | 207.94 | 365.81 |
| A2 | 158.52 | 248.87 | 229.04 | 407.39 |

### 哪些更新省下處理時間

逐筆配對相同音訊和更新位置，按解碼步數分組。第一步為完整預填，後續為單列。下表每格依序是正序與反序，時間為組內合計 ms。處理從開始執行到返回，排除開始前的等待。

| 分組 | 每趟筆數 | 每趟單列步數 | 處理較快的筆數 | 解碼 GPU 節省 | 處理節省 |
|---|---:|---:|---:|---:|---:|
| 暫定只預填 | 32 | 0 | 24／14 | −3.40／−7.03 | 60.09／−30.19 |
| 暫定 2–8 步 | 96 | 366 | 74／64 | 109.89／113.53 | 375.70／102.57 |
| 暫定至少 9 步 | 82 | 1,016 | 69／66 | 743.05／562.08 | 1,036.04／518.74 |
| 結尾 | 30 | 387 | 29／27 | 312.37／284.94 | 440.30／300.08 |

只預填的 32 筆從未使用預取，處理時間仍有變動。至少 9 步的暫定更新貢獻最多解碼 GPU 節省。這組在正序還少了 107.10 ms 命令編碼和 60.03 ms 其餘等待，反序分別為多 3.83 ms、少 0.22 ms。無法把所有處理差異都歸給注意力核心。

### 啟動、記憶體與整趟耗時

權重核對、模型建立與工作階段建立皆在回放時鐘啟動前完成。每趟重新啟動程序，未清空系統快取。記憶體為程序峰值，時間為 ms。解碼其餘等待等於提交至返回扣掉 GPU，含排程與喚回等成本。

| 趟次 | 權重核對 | 模型建立 | 工作階段 | 峰值 MiB | 聲學 GPU | 解碼 GPU | 解碼命令編碼 | 解碼其餘等待 | 全部處理 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 1,931.78 | 688.04 | 15.05 | 7,739.84 | 7,613.19 | 18,884.49 | 624.83 | 913.58 | 29,499.19 |
| B1 | 1,784.44 | 570.45 | 13.19 | 7,734.66 | 7,653.23 | 17,722.57 | 411.00 | 727.15 | 27,587.06 |
| B2 | 1,869.75 | 579.30 | 14.49 | 7,727.54 | 7,861.46 | 17,582.77 | 324.89 | 685.89 | 27,395.14 |
| A2 | 1,890.34 | 586.68 | 14.50 | 7,726.88 | 7,831.24 | 18,536.29 | 311.87 | 684.48 | 28,286.34 |

B 的程序峰值正序少 5.18 MiB，反序多 0.66 MiB。測量沒有顯示穩定的記憶體增減。只驗證這台 M5 Max 的 TensorOps 路徑，未測其他晶片、麥克風、MCP 多人共用或長時間串流。

## 重跑方式

由專案根目錄執行。實測 Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、Python 3.15.3。依 [D122](2026-12-20-blackbear-int8-stages.md#重跑方式) 和 [D123](2026-12-20-blackbear-half-head.md#重跑方式) 準備已授權快照、D114 參考與原速紀錄、D117 完整預填檔、D121 位置清單及整合測試資料。16 kHz 單聲道 PCM16 共 144.91 秒，暫定上限 160 步，結尾上限 448 步，無熱詞與自訂提示。

模型版本 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式版本 `504dd66659859d184ad48d6aa502c74898298830`。模型、原始音訊、逐筆計時及執行檔留在忽略目錄。以下帶時間的路徑為這次輸出，重跑時使用當次列印的檔名。

| 本次使用的檔案 | SHA-256 |
|---|---|
| D114 語音參考清單 | `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763` |
| D117 完整預填 | `4f98403d84294707314a6bd4f70ab88e8cb7872ff8b189a2cb7ed312d825a7c2` |
| D121 位置清單 | `baaf82806b9e5c49c2e5d7390ea051cbf4c56d43a7255ddb851d1b7a868f9dbe` |
| 正確性測試執行檔 | `cbbe73cfa43fa60ba4b837de38a44230f427eca3bfbc369fd93ae32bf94e4607` |
| 四趟原速執行檔 | `2732b94cf13f194277bd2754acc6d892b79470b9a258e7a6b2f99c2b9a516cc9` |

### 先驗證選字與實際派送

依序執行。若有任何差異，查看第一個不同位置，停止後續速度比較。下列 Cargo 參數沿用到最後的回歸檢查。

```sh
mkdir -p .local/d129
set -- --release --locked --offline --config "build.build-dir=\"$PWD/.local/d129/build\"" \
  --target-dir .local/d129/target
(
  set -e
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  export BLACKBEAR_TAIL_POSITIONS="$PWD/.local/d121/paced-1797693636/tail-positions.json"
  export BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2"
  for test in ops::metal::decode_probe::int8_prefetch_matches_online_softmax \
              blackbear::decode_bench::half_head_bench::int8_prefetch_partials \
              blackbear::decode_bench::half_head_bench::int8_prefetch_corpus \
              blackbear::tests::int8_prefetch_parity; do
    cargo test "$@" -p openformosa-rs-runtime --lib "$test" -- --ignored --exact --nocapture
  done
)
```

核對預取次數、邏輯投影、實際派送、跨步輸出摘要與固定位置計時。依單列呼叫當下可見的 K/V 長度分組。

```sh
python3 -B - .local/d129/int8-prefetch-partials-1797749485974.jsonl .local/d129/int8-prefetch-corpus-1797749542440.jsonl <<'PY'
import json, sys
from pathlib import Path
from statistics import mean

for path, order in zip(sys.argv[1:], ([False, True, True, False], [False, True]), strict=True):
    header, *rows = map(json.loads, Path(path).read_bytes().splitlines())
    assert header["order"] == order and header["int8_mlp"] and header["tensor_ops"]
    targets = set(map(tuple, header["positions"]))
    assert len(targets) == (17 if len(order) == 4 else 0)
    for slot, enabled in enumerate(order):
        group = [r for r in rows if r["slot"] == slot]
        steps = sum(r["signature"]["steps"] for r in group)
        assert (len(group), steps) == ((74, 821) if targets else (240, 2009))
        for r in group:
            n = r["signature"]["steps"] - 1
            assert not r["differences"] and r["first_changed_id_index"] is None
            assert r["prefetch_kv"] is enabled and not r["fused_mlp"] and not r["half_head"] and not r["half_attention"]
            assert r["head_calls"] == r["attention_calls"] == 0
            assert r["int8_calls"] == 87*n and r["fused_mlp_calls"] == 0
            assert r["token_dispatches"] == 469*n and r["prefetch_calls"] == 22*n*enabled
        print(slot, len(group), steps,
              *(sum(r[k] for r in group) for k in ("int8_calls", "prefetch_calls", "token_dispatches")))
        if targets:
            chosen = [r for r in group if (r["name"], r["index"]) in targets]
            calls = [c for r in chosen for c in r["calls"][1:]]
            assert (len(chosen), len(calls)) == (17, 303)
            print("ms", round(mean(r["calls"][0]["gpu_ms"] for r in chosen), 8),
                  *(round(mean(c[k+"_ms"] for c in calls), 8) for k in ("encode", "gpu", "wait", "wall")))
            timed = [(r["calls"][0]["rows"] + i, c["gpu_ms"]) for r in chosen
                     for i, c in enumerate(r["calls"][1:], start=1)]
            print("context", min(x for x, _ in timed), max(x for x, _ in timed))
            for start in (64, 96, 128):
                group_ms = [ms for x, ms in timed if start <= x < start + 32]
                print(start, len(group_ms), round(mean(group_ms), 8))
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
    trial = read("int8-prefetch-", kind, 1797749599)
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
        assert e["int8_mlp_calls"] == 87*tokens and e["prefetch_calls"] == 22*tokens
        assert e["int8_token_dispatches"] == 469*tokens and e["fused_mlp_calls"] == 0
        assert e["half_head_calls"] == e["half_attention_calls"] == 0
    print(kind, len(trial), len(events), sum(e["steps"] for e in events),
          sum(e["int8_mlp_calls"] for e in events), sum(e["prefetch_calls"] for e in events), sum(e["int8_token_dispatches"] for e in events))
PY
```

### 原速回放

每趟獨立啟動，約需 10 分鐘完成四趟。關閉逐步計時，以連續時鐘涵蓋 30 段。本次目錄為 `.local/d129/paced-1797749772`。

```sh
cargo build "$@" -p openformosa-rs --example blackbear_stream --features blackbear-validation
(
  set -e
  dir=".local/d129/paced-$(date +%s)"
  mkdir "$dir"
  echo "$dir"
  for pass in a1 b1 b2 a2; do
    set -- --model .local/blackbear-full-fb9e3fb --audio .local/ice-speech/audio-check \
      --reference .local/ice-speech/reference.json --trial paced-once --tensor-ops --int8-mlp
    case "$pass" in
      b*) set -- "$@" --int8-prefetch ;;
    esac
    .local/d129/target/release/examples/blackbear_stream "$@" --output "$dir/$pass.jsonl"
    python3 -B tools/reference/blackbear_profile.py --reference .local/ice-speech/reference.json \
      "$dir/$pass.jsonl" > "$dir/$pass-report.json"
  done
  python3 -B tools/reference/blackbear_paced.py --reference .local/ice-speech/reference.json \
    --baseline .local/d114/baseline.jsonl --int8-prefetch "$dir" > "$dir/comparison.json"
  cat "$dir/comparison.json"
)
```

以下從報表重算各趟交付與分組差異。每個分組的兩列依次列出正反序的處理、解碼 GPU、解碼命令編碼、解碼等待扣除 GPU、前筆阻塞及交付合計節省。另比對 D121 固定位置的勝出筆數與平均節省。重跑時改用當次原速目錄。

```sh
python3 -B - .local/d129/paced-1797749772 <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
data = json.loads((root/"comparison.json").read_bytes())
assert data["checked_d114"]
for tag, row in data["runs"].items():
    partial, final = row["partial"], row["final"]
    assert (partial["events"], final["events"], partial["steps"]+final["steps"]) == (210, 30, 2009)
    assert row["int8_calls"] == 153903 and row["fused_mlp_calls"] == 0
    assert row["prefetch_calls"] == 38918*tag.startswith("b")
    assert row["half_head_calls"] == row["half_attention_calls"] == row["reused_rows"] == 0
    times = {k: partial["totals_ms"][k]+final["totals_ms"][k] for k in partial["totals_ms"]}
    print(tag, "P95 ms, late, peak MiB, setup ms", partial["p95_ns"]/1e6, final["p95_ns"]/1e6,
          partial["late"], final["late"], row["peak_mib"],
          *(round(v, 2) for v in row["setup_ms"].values()))
    print("totals ms", *(round(times[k], 3) for k in ("encoder_gpu","decoder_gpu","decoder_encode")),
          round(times["decoder_wait"]-times["decoder_gpu"], 3), round(times["service"], 3))
    for name in ("mixed_03", "mixed_04"):
        print(name, *(round(row[name][k+"_ms"],3) for k in ("last_partial","busy","service","delivery")))

result = data["candidates"]["prefetch_kv"]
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
python3 -B - .local/d129/paced-1797749772 <<'PY'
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

python3 -B - .local/d129/paced-1797749772 <<'PY'
import json, sys, math
from pathlib import Path
root=Path(sys.argv[1])
for tag in ("a1", "b1", "b2", "a2"):
    _, *clips = map(json.loads, (root/f"{tag}.jsonl").read_bytes().splitlines())
    groups = [[], []]
    previous = 0
    for clip in clips:
        for i,e in enumerate(clip["events"]):
            end,due,start = (e[k+"_ns"] for k in ("end","due","start"))
            busy=max(0,previous-due)
            groups[i+1==len(clip["events"])].append(((end-due)/1e6,clip["name"],i,
                e["steps"], busy/1e6, (start-due-busy)/1e6, (end-start)/1e6, e["decoder"]["gpu_ms"],
                e["decoder"]["encode_ms"],e["decoder"]["wait_ms"]-e["decoder"]["gpu_ms"]))
            previous=end
    for g in groups:
        rank=math.ceil(len(g)*.95)-1
        print(tag, *(round(k,4) if isinstance(k,float) else k for k in sorted(g)[rank]))
PY
```

### 回歸檢查

沿用上方的 Cargo 參數。第一項為原速之後的固定位置複測，結束後把上方統計指令的第一個 JSONL 換成複測檔名再算一次。本次為 `.local/d129/int8-prefetch-partials-1797750366571.jsonl`。另以 D118 的六個本機輸入驗證共用的時間切分，D119 至 D129 依各自紀錄重算。

```sh
(
  set -e
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  export BLACKBEAR_TAIL_POSITIONS="$PWD/.local/d121/paced-1797693636/tail-positions.json"
  export BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2"
  for test in blackbear::decode_bench::half_head_bench::int8_prefetch_partials \
              blackbear::tests::prefetch_parity \
              ops::metal::decode_probe::prefetch_matches_online_softmax \
              blackbear::decode_bench::head_windows::head_switch \
              blackbear::decode_bench::half_head_bench::fused_mlp_partials; do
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
| Metal 回歸 | D115 的合成注意力和兩種 Metal 整合、D124 的詞表切換、D128 的四趟固定位置均通過，後者每趟核對 74 筆歷史 |
| 離線工作區 | 預設與 `blackbear-validation` 各 262 項通過、95 項略過。全部功能 272 項通過、104 項略過。上述硬體與授權語料測試另跑 |
| 選項限制 | 驗證範例拒絕 `--trial paced` 及同時指定 `--int8-mlp --prefetch-kv`，都在開啟輸入檔之前停止 |
| 驗證工具 | 124 項 Python 測試通過，含預填誤啟用、預取次數不符、混用其他選項。D118 至 D128 的既有本機報表重算一致，D129 的每趟及配對報表亦一致 |
| 交接與發行 | 59 份文件、415 個公開檔案、38 項排除與上游聲明、178 個 Cargo 套件通過檢查。六段 shell 語法、統計重算、Rust 格式及 Git 空白檢查通過 |
| Clippy | 仍有[原有的固定長度分塊建議](../../crates/runtime/src/graph/batch.rs#L171)，本輪未修改該檔 |

## 留給下一位

這輪只通過結尾交付。要回到基準，從原速範例移除 `--int8-prefetch`，保留 `--int8-mlp`。正式 CLI 的 `--int8-mlp` 和 `--prefetch-kv` 仍互斥，MCP 不開放此組合。

[D126 的 FP16 注意力投影](2026-12-20-blackbear-half-attention.md)通過暫定，結尾未達標。本輪剛好相反。兩次量測在不同時段，無法直接相加。下一步在測試建置固定 INT8 MLP、FP32 詞表及預填，讓注意力投影精度與 K/V 預取可分別切換。先比較下列四組。

| 組別 | 單列 FP16 投影次數 | 單列預取次數 |
|---|---:|---:|
| A 僅 INT8 MLP | 0 | 0 |
| H 加 D126 | 88 | 0 |
| P 加 D129 | 0 | 22 |
| B 同時啟用 | 88 | 22 |

每組每步單列維持 87 次 INT8 投影與 469 次派送。沿用 17 個位置、30 段逐步選字、整合案例與長音檔，若有差異就記下第一個改變的位置，停止速度比較。通過後再以同一執行檔做四組正反序原速回放，先驗收 B 相對 A 的兩項交付 P95、暫定逾時與程序峰值，再分開比較 B 對 H、P 的增益。FP16 權重副本在 D126 多用約 289–297 MiB，需確認其代價。
