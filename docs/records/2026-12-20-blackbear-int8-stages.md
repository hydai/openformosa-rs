# 2026-12-20．I13 BlackBear 啟用 INT8 後的單步解碼成本

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D122](../decisions.md)

## 對照與目的

從 `1f18110` 接續。[D121](2026-12-19-blackbear-tile-prefix.md#取出慢更新的位置) 的六趟原速回放，達到各趟暫定字幕交付 P95 的位置去重後有 17 個，都來自混講錄音。[D115](2026-12-19-blackbear-stages.md) 的 FP32 案例有接近一半的派送時間花在 MLP 投影。[D116](2026-12-19-blackbear-quant.md) 只量化這部分。換成 INT8 後，下一項值得改的是哪段運算？

分兩組回答。第一組取 D121 的位置，定位每一步裡的時間分布。另一組重播完整 30 段，檢查實際交付，使用事先訂好的 [D119 門檻](2026-12-19-blackbear-paced.md)。兩組各自比較相同的輸入與工作量。

## 實作與選擇

- [測試版增量重放](../../crates/runtime/src/blackbear/int8_stages.rs)讀入依錄音及零起算序號排序的清單。先檢查代號存在於固定的參考清單、序號對應完整的 640 ms 音訊包，拒絕重複或亂序。每段從第一包開始，以同一精度一路生成到最後一個目標。保留當時的聲學狀態以及由前文決定的已確認字幕。沒有把先前的選字餵給另一組。
- [Metal 測試後端](../../crates/runtime/src/ops/decode_probe.rs)共用一份 FP32 權重，另外一次打包每組 32 個權重的 INT8。兩條路都以 FP32 預填，再由測試後端逐步選擇原版或 [D116 派送](../../crates/runtime/src/ops/mlp_int8.rs)。每個 INT8 單列步驟必須實際替換 87 次 MLP 投影，預填及 FP32 不得替換。正式路徑另由原速程序驗證。
- [計數器](../../crates/runtime/src/ops/counters.rs)依矩陣形狀辨識兩類 `gemv_q8`。第一個參數在此為縮放索引的位移量，不能用 FP32 的列數判斷。每步 19 種共 469 次派送，包括 58 次 gate 或 up 和 29 次 down。
- [分項分析](../../tools/reference/blackbear_int8_stages.py)以 [D117 完整預填](2026-12-19-blackbear-prefix.md)逐包核對解碼輸入、第一組分數、全部生成 ID、暫定與已確認字幕的摘要，以及步數、聲學列數、預填列數和兩個模型的 TensorOps 派送。核對包含目標之前的每一包。只有目標會留下分項計時。所有原始紀錄留在 `.local/`。
- [原速分析](../../tools/reference/blackbear_paced.py)加上 `--int8-only` 才會接受四趟。預設仍要六趟。四趟模式拒收第三組候選檔案，不能和前綴分析合用。CLI、MCP、公開 API 和核心計算不變。

## 17 個位置的單步解碼

先用第一段的指定範圍分別暖機 FP32、INT8。正式順序為 FP32、INT8、FP32 加計數器、INT8 加計數器，再反向一遍。每趟重建 8 段的 74 筆暫定、821 步。指定的 17 筆各有 15–24 步，扣掉各自預填後，合計 303 次單列步驟。每趟 INT8 在這 17 筆替換 26,361 次投影。八趟全部 592 筆歷史均符合 D117，包含第一組分數與逐步 ID。後續每個分數的位元是否相同未作要求。

### 不開啟派送計數器

下表是每次單列呼叫的平均毫秒數。主機從進入解碼呼叫量到取回分數，下一次 CPU 選字在呼叫外。提交至返回包含 GPU 執行，兩者差值還包括排程與返回的開銷。其餘為主機呼叫扣除編碼和提交至返回。

| 次序 | 主機呼叫 | 命令編碼 | 提交至返回 | 其中 GPU | 提交至返回減 GPU | 其餘 |
|---|---:|---:|---:|---:|---:|---:|
| 正序 FP32 | 10.442 | 0.139 | 10.247 | 9.979 | 0.267 | 0.056 |
| 正序 INT8 | 7.104 | 0.159 | 6.905 | 6.637 | 0.268 | 0.040 |
| 反序 INT8 | 7.350 | 0.195 | 7.105 | 6.728 | 0.377 | 0.050 |
| 反序 FP32 | 11.979 | 0.265 | 11.651 | 11.115 | 0.536 | 0.063 |

INT8 每步主機呼叫中，GPU 執行仍占 93.4% 和 91.5%。17 筆平均到第一個 ID 的解碼時間，正序從 30.63 變 30.70 ms，反序從 31.96 變 30.98 ms。完整解碼平均從 219.01 降至 159.58 ms 和 247.70 降至 164.39 ms。反序 FP32 的聲學時間也從前一趟 FP32 的 22.93 變成 28.64 ms。這組測試重建已選出的案例，有重跑波動，速度驗收另看原速程序。

### 開啟派送計數器

每個派送使用獨立的 Metal 編碼器。開啟計數器後，INT8 每步 GPU 平均變成 8.605 和 8.546 ms。下表合併兩個方向，各 606 步，以分項時間總和為分母，不含派送間空檔。分項時間不能直接從上一表的主機呼叫扣掉。

| 運算 | FP32 每步 ms | FP32 占比 | INT8 每步 ms | INT8 占比 |
|---|---:|---:|---:|---:|
| MLP 投影 | 5.222 | 49.21% | 1.803 | 25.09% |
| 注意力 Q、K、V 與輸出投影 | 1.456 | 13.72% | 1.468 | 20.43% |
| 詞表輸出 | 1.202 | 11.32% | 1.200 | 16.70% |
| 注意力與旋轉位置編碼 | 0.950 | 8.96% | 0.945 | 13.15% |
| Mamba 投影 | 0.922 | 8.69% | 0.922 | 12.83% |
| 嵌入、正規化、殘差、SwiGLU 和狀態複製 | 0.761 | 7.18% | 0.750 | 10.44% |
| Mamba 卷積與狀態更新 | 0.098 | 0.92% | 0.098 | 1.36% |
| 派送總和 | 10.611 | 100% | 7.184 | 100% |

MLP 的 gate 和 up 合計從 3.399 降到 1.178 ms，down 從 1.823 降到 0.624 ms。其餘仍以 FP32 計算的三組投影合計占 INT8 路徑派送時間的 49.96%。它們的絕對時間和對照接近，占比上升主要是 MLP 變快。正反向的 INT8 注意力投影各占 20.39% 和 20.47%，詞表輸出各占 16.71% 和 16.69%。

依 Clippy 建議將音訊切包改為固定大小陣列後，另起程序完整重跑八趟，逐筆核對仍通過。按相同方法合併兩方向，INT8 的 MLP、注意力投影和詞表輸出分別占 24.71%、20.16%、16.40%，排序相同。關閉計數器時 INT8 每步 GPU 為 6.842 和 6.840 ms。複測與第一輪分開列出。

### 權重能否無損改存 16 位元？

直接檢查已核准快照的 FP32 位元。BF16 欄計算低 16 位非零的元素數。FP16 欄計算轉為 FP16 再轉回 FP32 後位元有變的元素數。兩組權重都無法直接無損縮小。這項檢查沒有跑低精度推論，尚不知道會不會改變下一個 ID。

| 權重 | 矩陣數 | 元素數 | 不能精確表示為 BF16 | FP16 往返有變 |
|---|---:|---:|---:|---:|
| 詞表輸出與嵌入共用 | 1 | 176,553,984 | 176,550,569 | 176,527,087 |
| 注意力 Q、K、V 與輸出 | 88 | 155,713,536 | 155,710,620 | 155,689,755 |

## 30 段原速交付

同一個執行檔依序啟動四次。A 是完整 FP32，B 只加 `--int8-mlp`。都使用 TensorOps，關閉前綴重用、注意力預取、Split-K 和額外計時。沿用單一連續時鐘，從音訊應到時刻算到字幕可用，包含等待前一筆完成的時間。模型啟動和驗證在時鐘開始前完成。

四趟的每筆工作與 D114 相符，每趟 210 筆暫定、30 筆結尾，合計 2,009 步。每筆聲學與解碼的 TensorOps 派送為 45、210 次，沒有 CPU 回退。B 每趟另有 (2,009 − 240) × 87 = 153,903 次 INT8 投影替換。

| 趟次 | 暫定交付 P95 | 結尾交付 P95 | 聲學 GPU 合計 | 解碼 GPU 合計 | 程序峰值 |
|---|---:|---:|---:|---:|---:|
| A1 FP32 | 267.74 ms | 535.55 ms | 7.52 s | 25.24 s | 6,995.49 MiB |
| B1 INT8 | 200.60 ms | 438.29 ms | 7.54 s | 18.55 s | 7,731.62 MiB |
| B2 INT8 | 199.60 ms | 404.40 ms | 7.50 s | 18.48 s | 7,732.59 MiB |
| A2 FP32 | 259.01 ms | 569.26 ms | 7.23 s | 24.41 s | 6,990.57 MiB |

| 交付 P95 | A1 與 A2 絕對差 | 正序 A1 減 B1 | 反序 A2 減 B2 |
|---|---:|---:|---:|
| 暫定 | 8.73 ms | 67.14 ms（25.08%） | 59.41 ms（22.94%） |
| 結尾 | 33.71 ms | 97.26 ms（18.16%） | 164.86 ms（28.96%） |

用未四捨五入的奈秒判斷。840 筆暫定全部在 640 ms 內。120 筆結尾中有一筆超過 640 ms。A2 的 33 ms 末包等了前一筆 203.04 ms，再處理 446.20 ms，交付 649.25 ms，連帶使下一段第一包等待 9.25 ms。B1 和 B2 同一筆分別在 451.08 和 461.10 ms 交付。

每趟 82 筆至少 9 步的暫定更新，在兩個方向都逐筆縮短處理時間。32 筆只有預填的暫定更新沒有使用 INT8，正反序分別有 16、24 筆比對照快，不能把這些差距歸給量化。

### 原本的慢更新仍有代表性嗎？

每趟各有 11 筆達到該趟暫定交付 P95，其中 A1、B1、B2、A2 各有 10、9、10、11 筆落在先前選出的 17 個位置。這 17 筆在兩方向都逐筆提早交付，平均快 73.60 和 70.57 ms。相同事件的解碼 GPU 時間平均少 65.43 和 59.20 ms，包含預填。這些平均值只描述指定位置。上表的 P95 使用各趟全部暫定或全部結尾。

### 啟動與記憶體

| 趟次 | 快照驗證 | 模型建立 | 工作階段建立 |
|---|---:|---:|---:|
| A1 | 4,636.13 ms | 656.47 ms | 18.29 ms |
| B1 | 1,895.66 ms | 685.31 ms | 13.16 ms |
| B2 | 1,880.49 ms | 584.84 ms | 15.59 ms |
| A2 | 1,762.14 ms | 594.38 ms | 18.63 ms |

沒有清空作業系統的檔案快取。A1 驗證比其餘三次久，啟動不列倍率。INT8 仍保留預填所需的 FP32 權重，額外打包 769,720,320 位元組。兩方向程序峰值分別多 736.13、742.02 MiB。

## 重跑方式

從根目錄執行。Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、Python 3.15.3。依 [D117](2026-12-19-blackbear-prefix.md#重跑方式) 準備模型、[D114 原速基準](2026-12-19-blackbear-profile.md#重跑方式)及完整預填紀錄，再按 [D121](2026-12-19-blackbear-tile-prefix.md#取出慢更新的位置) 取出指定位置。沿用 144.91 秒的國語、臺語與混講語音，16 kHz 單聲道 PCM16，無自訂提示和熱詞。暫定上限 160 步，結尾 448 步。

- 模型版本 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式 `504dd66659859d184ad48d6aa502c74898298830`。
- 參考清單 SHA-256 為 `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763`。
- 本次位置清單 SHA-256 為 `baaf82806b9e5c49c2e5d7390ea051cbf4c56d43a7255ddb851d1b7a868f9dbe`。重新跑 D121 可能取得不同位置與筆數。
- 四趟原速共用的執行檔 SHA-256 為 `515465bf5af7ae0723f5a7c650d48f62fb888b48bb79761faafca4e988e57fa8`。逐筆紀錄使用本機這輪的檔名，重跑請替換成各步實際輸出的新檔名。

### 完整原速交付

```sh
mkdir -p .local/d122
set -- --release --locked --offline --config "build.build-dir=\"$PWD/.local/d122/build\"" \
  --target-dir .local/d122/target
cargo build "$@" -p openformosa-rs --example blackbear_stream
(
  set -e
  dir=".local/d122/paced-$(date +%s)"
  mkdir "$dir"
  echo "$dir"
  for pass in a1 b1 b2 a2; do
    set -- --model .local/blackbear-full-fb9e3fb --audio .local/ice-speech/audio-check \
      --reference .local/ice-speech/reference.json --trial paced-once --tensor-ops
    case "$pass" in
      b*) set -- "$@" --int8-mlp ;;
    esac
    echo "$pass"
    .local/d122/target/release/examples/blackbear_stream "$@" --output "$dir/$pass.jsonl"
    python3 -B tools/reference/blackbear_profile.py --reference .local/ice-speech/reference.json \
      "$dir/$pass.jsonl" > "$dir/$pass-report.json"
  done
)
python3 -B tools/reference/blackbear_paced.py --reference .local/ice-speech/reference.json \
  --baseline .local/d114/baseline.jsonl --int8-only .local/d122/paced-1797718302
```

以下另外檢查 D121 位置在本輪的交付分布與逐筆改善，僅輸出彙總。

```sh
python3 -B - .local/d122/paced-1797718302 .local/d121/paced-1797693636/tail-positions.json <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, "tools")
from reference.blackbear_paced import INT8_ORDER, analyze, p95, read

folder = Path(sys.argv[1])
selected = set(map(tuple, json.loads(Path(sys.argv[2]).read_bytes())))
report = analyze(Path(".local/ice-speech/reference.json").read_bytes(), folder,
                 Path(".local/d114/baseline.jsonl"), int8_only=True)
assert report["tensor_ops"]
runs = {}
for tag in INT8_ORDER:
    _, rows = read(folder / f"{tag}.jsonl")
    events = {(r["name"], i): e for r in rows for i, e in enumerate(r["events"][:-1])}
    delay = {k: e["end_ns"] - e["due_ns"] for k, e in events.items()}
    tail = {k for k, d in delay.items() if d >= p95(list(delay.values()))}
    runs[tag] = {k: (delay[k]/1e6, events[k]["decoder"]["gpu_ms"]) for k in selected}
    print(tag, len(tail & selected), len(tail), sum(events[k]["steps"] - 1 for k in selected))
for turn in ("1", "2"):
    for i, field in enumerate(("delivery", "decoder_gpu")):
        saved = [runs["a"+turn][k][i] - runs["b"+turn][k][i] for k in selected]
        print(turn, field, sum(s > 0 for s in saved), round(mean(saved), 2))
PY
```

### 目標位置的解碼計時

以下沿用上方的 Cargo 參數。若需重建 D117 完整預填檔，可先執行 `cargo test "$@" -p openformosa-rs-runtime --lib blackbear::decode_bench::prefix_bench::tensor -- --ignored --exact --nocapture`。

```sh
positions="$PWD/.local/d121/paced-1797693636/tail-positions.json"
BLACKBEAR_TAIL_POSITIONS="$positions" cargo test "$@" -p openformosa-rs-runtime --lib \
  blackbear::decode_bench::int8_stages::replay_partials -- --ignored --exact --nocapture
python3 -B tools/reference/blackbear_int8_stages.py --reference .local/ice-speech/reference.json \
  --positions "$positions" --baseline .local/d117/prefix-m4-false-1797693196373.jsonl \
  .local/d122/stages-1797739628764.jsonl
```

複測使用 `.local/d122/stages-1797740016670.jsonl`。分項報表的 `passes` 保存八趟結果，`combined` 合併同精度的兩趟派送時間後才計算占比。

### 檢查權重的可表示範圍

只有這段離線檢查使用 NumPy，本次為 2.5.5。掃描時唯讀開啟權重，先核對 [BlackBear 版本和檔案](../../references/blackbear-asr.json)。不轉存模型。

```sh
python3 -B - <<'PY'
import hashlib
import json
import re
from pathlib import Path

import numpy as np

p = Path(".local/blackbear-full-fb9e3fb/barbet/model.safetensors")
pin = json.loads(Path("references/blackbear-asr.json").read_bytes())
with p.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == pin["files"]["barbet/model.safetensors"]["sha256"]
    f.seek(0)
    n = int.from_bytes(f.read(8), "little")
    meta = json.loads(f.read(n))
print(np.__version__)
for kind, pattern, expected in (
    ("head", r"model\.embed_tokens\.weight", 1),
    ("attention", r"model\.layers\.\d+\.mixer\.[qkvo]_proj\.weight", 88),
):
    tensors = [v for k, v in meta.items() if re.fullmatch(pattern, k)]
    assert len(tensors) == expected
    size = bf_diff = fp_diff = 0
    for t in tensors:
        lo, hi = t["data_offsets"]
        assert t["dtype"] == "F32" and hi-lo == 4*np.prod(t["shape"])
        a = np.memmap(p, mode="r", dtype="<f4", offset=8+n+lo, shape=((hi-lo)//4,))
        for i in range(0, len(a), 2**20):
            x = np.asarray(a[i:i+2**20])
            assert np.isfinite(x).all()
            size += len(x)
            bf_diff += np.count_nonzero(x.view("<u4") & 65535)
            fp_diff += np.count_nonzero(x.astype("<f2").astype("<f4").view("<u4") != x.view("<u4"))
    print(kind, len(tensors), size, bf_diff, fp_diff)
PY
```

### 回歸檢查

```sh
cargo test "$@" -p openformosa-rs-runtime --lib \
  ops::metal::mlp_int8::packed_gemv_matches_expanded_weights -- --ignored --exact --nocapture
cargo test "$@" -p openformosa-rs-runtime --lib \
  blackbear::decode_bench::decoder_stages -- --ignored --exact --nocapture
python3 -B tools/reference/blackbear_stages.py .local/d115/decode-1797739881944.jsonl
BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2" cargo test "$@" -p openformosa-rs-runtime --lib \
  blackbear::tests::int8_mlp_parity -- --ignored --exact --nocapture
cargo fmt --all -- --check
cargo test "$@" --workspace --all-targets
cargo test "$@" --workspace --all-targets --all-features
cargo clippy "$@" -p openformosa-rs-runtime --all-targets --message-format short
python3 -B -m unittest discover -s tools
python3 -B tools/check_plan.py
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
git diff --check
```

## 驗收與限制

| 驗收 | 預期 | 結果 | 判定 |
|---|---|---|---|
| V06 歷史與逐步派送 | 從首包重建，逐筆符合 D117 | 每趟 74 筆完全相符，每個取樣步驟 469 次派送，每個 INT8 單列步驟 87 次替換 | 通過 |
| V06 完整原速 | 比對 D114 每筆輸出及工作量 | 960 筆更新、8,036 步均符合，840 筆暫定無逾時 | 通過 |
| V09 原速交付 | 正反向改善都超過 FP32 重跑差，暫定逾時不增加 | 暫定省 67.14 和 59.41 ms，結尾省 97.26 和 164.86 ms | 通過 |
| V06 正式整合 | 兩個 Metal 後端對上參考 | 9 案各跑整段、增量與重播，54 組共 214 筆更新，另兩組長音檔均通過 | 通過 |

正式 INT8 整合輸出存於 `.local/ice-release-v2/int8-mlp-{native,long}-1797739894.jsonl`。另比對 D114 的 `{native,long}-1797682754.jsonl`，核對各筆步數、字幕、135,720 次 INT8 替換與長檔分窗。D115 原版兩個固定案例與合成量化矩陣也通過。D115 的重跑命令改為精確指定原來三項實驗，已用 `--list` 確認不會誤跑需要 D121 位置清單的新測試。

預設 Rust 測試 259 項通過、75 項略過，完整功能含 OCR 為 269 項通過、84 項略過。前述裝置與模型測試另行執行。Python 95 項通過。D119、D120、D121 報表重算後與原檔逐位元組相同。格式、52 份文件的連結與追蹤、178 個 Cargo 套件授權和 395 個公開檔案檢查通過。Clippy 只剩 [batch.rs 的既有警告](../../crates/runtime/src/graph/batch.rs#L171)。

只測試一台 M5 Max。原速回放與分項計時在不同時段執行，各自使用同時段的對照。17 筆混講是事後挑選的高延遲位置，重複播放不增加獨立樣本數。長音檔只驗證分窗轉錄。未測麥克風、顯示、MCP、多使用者或其他裝置的交付延遲。維持 FP32 預設，移除 `--int8-mlp` 即回到對照設定。

## 留給下一位

優先單獨測試[詞表輸出投影](../../crates/runtime/src/graph.rs#L814)。它每步只派送一次就占 16.70%，可與 88 次注意力投影分開驗證。以現有 INT8 MLP 作為對照。先在測試建置增加一份 FP16 輸出權重，單列步驟讀入後以 FP32 做點積，預填和嵌入繼續讀原本的 FP32 矩陣。該副本按形狀另需 336.75 MiB，須實測增加的程序峰值。

先比對 D122 的 17 個位置及完整歷史，再回到 30 段逐步比對。若任一選字、步數或字幕改變，記錄首個差異並停在測試建置。若一致，再和只有 INT8 MLP 的版本做原速雙向比較。注意力投影與 K/V 預取保留為獨立候選，避免同一輪引入多個變數。
