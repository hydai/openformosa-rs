# 2026-12-20．I13 BlackBear 交付延遲與回放順序

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D131](../decisions.md)

## 對照與目的

從 `57ed267` 接續。[D130](2026-12-20-blackbear-attention-prefetch.md) 的雙開組在八趟程序中居中，僅開 INT8 MLP 的對照在首尾。這輪把雙開組放在首尾，再把 30 段錄音的起點向後移七段，檢查兩種字幕交付的改善是否都重現。沿用同一批錄音，沒有增加獨立樣本。

## 實作與選擇

- [回放範例](../../crates/cli/examples/blackbear_stream.rs)使用同一份 `blackbear-validation` 執行檔。A 固定 TensorOps、完整 FP32 預填、FP32 詞表和單列 INT8 MLP。B 另加 `--half-attention --int8-prefetch`，單列讀取 FP16 注意力投影權重，以 FP32 累加，依原順序更新線上 softmax。停用前綴重用、Split-K、FP16 詞表、合併派送和 CPU 回退。正式 CLI 和 MCP 不變。
- 每輪依 B1、A1、A2、B2 啟動四個獨立程序。先用 `--clip-offset 0`，再以 `--clip-offset 7` 將原先交錯的 30 段音訊循環左移七段。每段開始前重設轉錄狀態，30 段共用一條連續時鐘，依實際播放順序累計音訊到期時間。左移會改變每段所在的位置，保留大多數相鄰關係。
- [解碼器](../../crates/runtime/src/blackbear/text.rs)在測試與驗證建置保留最新一次更新的未裁切選字序列，含停止 ID。[Session](../../crates/runtime/src/blackbear/mod.rs)在呼叫返回後才供驗證範例計算小端序 u32 的 SHA-256。選字記錄有少量開銷，兩組都使用相同程式，雜湊不計入本筆的處理時間。沒有輸出原始 ID。
- [順序驗證工具](../../tools/reference/blackbear_order.py)先重算 D130 的完整四組對照，依原始 A1 與 B1 固定 8 筆結尾交付變慢的位置。從 D130 的四組完整選字紀錄逐筆取出一致的 ID 摘要，再對照 D114 字幕與工作量。每趟以錄音名稱和包序查找，另由[原速檢查](../../tools/reference/blackbear_profile.py)核對順序、時鐘、工作量與實際派送。不符即停止。
- [事先約定的門檻](../validation.md)沿用 D130。對每個起點分開比較 A1 減 B1、A2 減 B2。暫定及結尾的兩次交付 P95 節省都要大於同輪同項 A 的重跑差，且暫定超過 640 ms 的筆數不能增加。兩輪皆通過才算重現。另記錄程序峰值、啟動、短結尾和原 8 筆，不藉由合併樣本改變判定。

## 正確性與工作量

在 Apple M5 Max 重新跑 D130 的 A、H、P、B 逐步選字驗證。每組 240 筆，共 960 筆，內含輸入、首組分數、選字與字幕摘要。新舊完整檔案的 SHA-256 相同。新加的選字摘要亦逐筆符合原測試的摘要。

兩輪八趟共 1,920 筆原速更新，1,680 筆暫定、240 筆結尾的選字與字幕逐筆相同。沒有交付超過 640 ms，也沒有一段錄音的首包被上一段阻塞。每趟 2,009 步，其中 1,769 步是單列解碼，INT8 MLP 共 153,903 次。每筆聲學與解碼 TensorOps 各 45 和 210 次。B 每趟 FP16 注意力投影 155,672 次、K/V 預取 38,918 次，A 兩者皆為零。

## 結果與決策

**結尾通過兩輪，暫定只通過左移七段那一輪。** 四對的兩種 P95 都縮短，但在原順序下，兩次暫定節省都小於相同設定 A 重跑的差距。依事前門檻，雙開繼續只供驗證。正式介面與預設值維持原樣。

### 交付 P95

交付從音訊到期算到本筆完成，包含等待上一筆的時間。每趟分別取暫定第 200／210 筆、結尾第 29／30 筆，依奈秒排序計算。表中斜線左右分別為 A1 減 B1、A2 減 B2，百分比相對各自的 A。A 重跑差取絕對值，判定使用未四捨五入的資料。

| 起點偏移 | 字幕 | 節省 ms | 節省比例 | A 重跑差 ms | 判定 |
|---:|---|---:|---:|---:|---|
| 0 | 暫定 | 19.13／14.44 | 8.80%／7.48% | 24.58 | 未達 |
| 0 | 結尾 | 97.98／52.21 | 22.10%／13.12% | 45.44 | 通過 |
| 7 | 暫定 | 20.89／13.44 | 11.01%／6.68% | 11.54 | 通過 |
| 7 | 結尾 | 51.93／54.64 | 12.83%／13.71% | 6.30 | 通過 |

七趟結尾 P95 都落在 `mixed-04` 的 1 ms 末包，解碼 30 步。唯獨原順序 B1 落在 `mixed-02`，解碼 37 步。第一對的 97.98 ms 是兩個分布的 P95 差，不能視為同一筆末包的加速量。

### 各程序的時間和記憶體

按實際執行順序列出，時間單位為 ms。啟動三項在音訊計時前完成。B 比對應的 A 多用 295.30–304.23 MiB 程序峰值記憶體。

| 偏移 | 程序 | 暫定 P95 | 結尾 P95 | 峰值 MiB | 驗檔 | 建立模型 | 建立工作階段 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | B1 | 198.38 | 345.27 | 8,033.96 | 1,826.35 | 693.24 | 11.35 |
| 0 | A1 | 217.51 | 443.25 | 7,733.85 | 1,850.53 | 610.45 | 14.00 |
| 0 | A2 | 192.93 | 397.82 | 7,726.96 | 1,873.64 | 609.83 | 16.57 |
| 0 | B2 | 178.49 | 345.60 | 8,022.68 | 1,906.48 | 606.19 | 13.43 |
| 7 | B1 | 168.90 | 352.81 | 8,024.23 | 1,895.35 | 616.83 | 12.79 |
| 7 | A1 | 189.79 | 404.74 | 7,728.93 | 1,871.90 | 600.24 | 14.32 |
| 7 | A2 | 201.32 | 398.44 | 7,732.09 | 1,885.22 | 602.49 | 14.80 |
| 7 | B2 | 187.88 | 343.80 | 8,036.32 | 1,789.05 | 610.05 | 13.81 |

以下加總每趟 240 筆處理時間，單位為 ms。GPU 在命令等待內，拆開列出避免重複計算。處理總計另含聲學命令編碼、聲學其餘等待與命令外工作，排除音訊尚未到期的空檔與開始處理前的等待。

| 偏移 | 程序 | 聲學 GPU | 解碼 GPU | 解碼命令編碼 | 解碼等待扣除 GPU | 處理總計 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | B1 | 7,858.18 | 18,598.31 | 652.24 | 1,135.98 | 29,770.89 |
| 0 | A1 | 7,550.29 | 19,969.21 | 602.63 | 856.94 | 30,413.01 |
| 0 | A2 | 7,194.19 | 18,816.09 | 328.23 | 549.97 | 27,873.04 |
| 0 | B2 | 7,399.17 | 16,972.68 | 347.39 | 609.79 | 26,334.54 |
| 7 | B1 | 7,362.42 | 16,785.73 | 326.77 | 577.82 | 26,022.12 |
| 7 | A1 | 7,285.77 | 18,639.60 | 326.82 | 561.77 | 27,778.90 |
| 7 | A2 | 7,602.25 | 19,029.87 | 550.16 | 808.53 | 29,266.61 |
| 7 | B2 | 7,759.23 | 17,120.80 | 829.13 | 1,250.38 | 28,747.41 |

### D130 的 8 筆結尾有沒有再變慢

依結尾解碼步數分為短結尾（至多 8 步，20 筆）及長結尾（其餘 10 筆）。原 8 筆屬於短結尾，單列追蹤，不重複加總。除筆數外均為組內合計節省的 ms，正值表示 B 較快，斜線左右依序是第一、第二對。命令編碼與其餘命令等待各合併聲學及解碼。交付還包括開始前其餘等待和命令外工作，重算時核對所有分項總和。

| 偏移 | 組別 | B 較慢筆數 | 交付 | 上筆阻塞 | 聲學 GPU | 解碼 GPU | 命令編碼 | 其餘命令等待 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 短結尾 | 7／8 | 68.54／27.21 | 26.38／5.17 | 34.59／-41.06 | 51.31／76.81 | -12.94／-0.42 | -11.97／9.76 |
| 0 | 長結尾 | 1／0 | 367.21／425.67 | 50.78／26.38 | 3.49／19.55 | 382.21／408.80 | -17.82／-14.47 | -50.75／-6.77 |
| 0 | 原 8 筆 | 3／5 | 0.14／-20.04 | 0.00／0.00 | 5.63／-40.13 | 7.47／22.37 | -1.48／0.13 | -3.58／5.29 |
| 7 | 短結尾 | 6／7 | 34.72／111.72 | -5.09／-0.45 | 11.41／59.40 | 42.55／130.13 | -0.54／-24.07 | -6.51／-34.21 |
| 7 | 長結尾 | 0／1 | 432.97／328.56 | 30.72／36.19 | -19.51／-33.06 | 416.76／400.52 | 0.99／-27.79 | 5.45／-34.17 |
| 7 | 原 8 筆 | 1／3 | 23.44／37.04 | 0.00／0.00 | -2.81／28.95 | 26.32／41.91 | 0.09／-10.33 | 0.48／-15.31 |

- 原 8 筆在四對共 32 次比較中慢了 12 次，其中 10 次聲學 GPU 較慢，8 次解碼 GPU 反而較快。`nan-04` 慢三次，`nan-07` 與 `zh-08` 各兩次，其餘各一次。沒有任何一筆四對都慢。
- 全部短結尾 80 次比較慢了 28 次，其中 24 次聲學 GPU 較慢，17 次解碼 GPU 較快。長結尾 40 次比較只慢了 2 次。這些是同一批錄音的重複比較。聲學時間的變動值得追蹤，僅從這兩輪無法推論原因。

### 相同設定兩趟之間的暫定波動

只比較設定相同的 A1 與 A2。原順序 210 筆中有 158 筆 A1 較慢，左移後只有 63 筆。兩輪的平均差方向相反，不能假設第二趟一定會因暖機而更快。表內時間是同一筆的 A1 減 A2，再取組內平均，單位為 ms。只列解碼相關分項，其餘時間可由下方命令重算。

| 偏移 | 步數 | 暫定筆數 | A1 較慢 | 交付差 | 解碼 GPU | 解碼命令編碼 | 解碼等待扣除 GPU |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 32 | 22 | 3.42 | 0.75 | 0.17 | 1.12 |
| 0 | 2–8 | 96 | 70 | 8.01 | 3.50 | 0.47 | 0.81 |
| 0 | 9 以上 | 82 | 66 | 15.86 | 8.27 | 2.08 | 1.79 |
| 7 | 1 | 32 | 14 | -2.79 | -0.19 | -0.13 | -0.78 |
| 7 | 2–8 | 96 | 26 | -5.91 | -0.99 | -0.49 | -1.13 |
| 7 | 9 以上 | 82 | 23 | -7.39 | -2.35 | -1.39 | -0.92 |

兩輪都是 9 步以上的平均差距最大。起點與實測時段同時改變，這項事後分析只用來選下輪的定位方式。

回到原順序，同一錄音按從 0 起算的包序比對。A1 的 P95 是 `mixed-02` 第 9 號包，17 步，A1／A2 分別花 217.51／184.97 ms。A1 多花 32.54 ms，其中解碼 GPU 多 15.91 ms、解碼命令編碼多 7.07 ms、解碼其餘命令等待多 4.56 ms。A2 的 P95 是 `mixed-00` 第 14 號包，15 步，同一包卻是 A2 較慢，A1／A2 分別花 172.30／192.93 ms。兩筆都沒有上筆阻塞。

## 重跑方式

由專案根目錄執行。實測 Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、Python 3.15.3。依 [D122](2026-12-20-blackbear-int8-stages.md#重跑方式) 和 [D123](2026-12-20-blackbear-half-head.md#重跑方式) 準備已授權快照、D114 參考與原速紀錄、D117 完整預填檔、D121 位置清單及整合測試資料。16 kHz 單聲道 PCM16 共 144.91 秒，暫定上限 160 步，結尾上限 448 步，無熱詞與自訂提示。

模型版本 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式版本 `504dd66659859d184ad48d6aa502c74898298830`。模型、原始音訊、逐筆計時及執行檔留在忽略目錄。以下帶時間的路徑為這次輸出，重跑時使用當次列印的檔名。

| 本次使用的檔案 | SHA-256 |
|---|---|
| D114 語音參考清單 | `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763` |
| D117 完整預填 | `4f98403d84294707314a6bd4f70ab88e8cb7872ff8b189a2cb7ed312d825a7c2` |
| D121 位置清單 | `baaf82806b9e5c49c2e5d7390ea051cbf4c56d43a7255ddb851d1b7a868f9dbe` |
| 正確性測試執行檔 | `e14e6fcbb38b097ed6ec3e113edf3303c70e6b22562ef1ad8e3c63c5a802d3f6` |
| 八趟原速執行檔 | `450a664937d541786bbd1aabeca2473da322d1abc99f27e524eec30990597b42` |
| D130、D131 的完整逐步紀錄 | `365ebb8b21ca8edfc875612cc64983e123bcc403c77f4483403b66349ba3e961` |
| D131 固定分組與選字摘要 | `ec5fb451f2760c36362b85acab0bac13eccb9b1d3ae08a185d61c2173234ee2f` |

### 先驗證選字與實際派送

先依 [D130](2026-12-20-blackbear-attention-prefetch.md#重跑方式) 在 `57ed267` 保留完整選字紀錄和八趟原速檔案。工具保留這輪事先選好的 8 筆。若重建的 D130 計時選出不同的錄音，另記 `observed_on_rebuild`，避免改選樣本。

依序執行。若有任何差異，查看第一個不同位置，停止後續速度比較。下列 Cargo 參數沿用到最後的回歸檢查。

```sh
mkdir -p .local/d131
set -- --release --locked --offline --config "build.build-dir=\"$PWD/.local/d131/build\"" \
  --target-dir .local/d131/target
(
  set -e
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  export BLACKBEAR_TAIL_POSITIONS="$PWD/.local/d121/paced-1797693636/tail-positions.json"
  export BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2"
  cargo test "$@" -p openformosa-rs-runtime --features blackbear-validation --lib \
    blackbear::decode_bench::half_head_bench::attention_matrix_corpus -- --ignored --exact --nocapture
)
cargo build "$@" -p openformosa-rs --example blackbear_stream --features blackbear-validation
```

完整語料測試沿用 D130 的紀錄目錄。把第二個檔名換成這輪輸出，兩份紀錄都應有四組各 240 筆。

```sh
python3 -B - .local/d130/attention-matrix-corpus-1797751120533.jsonl .local/d130/attention-matrix-corpus-1797753375202.jsonl <<'PY'
import json, sys
from pathlib import Path
from collections import Counter
a,b=(list(map(json.loads,Path(p).read_bytes().splitlines())) for p in sys.argv[1:])
assert a==b and len(a)==961
print("D130 and D131 identical",Counter(row["slot"] for row in b[1:]))
PY
```

在回放前建立固定分組，若已有檔案則核對重算結果。固定分組和包含逐筆資料的報表都留在忽略目錄。

```sh
(
  set -eo pipefail
  make_order_plan() {
    python3 -B tools/reference/blackbear_order.py --reference .local/ice-speech/reference.json \
      --freeze .local/d114/baseline.jsonl .local/d130/paced-1797751693 \
      .local/d130/attention-matrix-corpus-1797751120533.jsonl
  }
  if test -f .local/d131/plan.json; then
    make_order_plan | cmp - .local/d131/plan.json
  else
    make_order_plan > .local/d131/plan.json
  fi
  shasum -a 256 .local/d131/plan.json
)
```

### 兩輪原速回放

同一執行檔依序啟動八次，約需 20 分鐘。本次目錄為 `.local/d131/paced-1797753810`。工具會在每趟完成後核對選字、字幕與工作量，最後核對完整程序順序及驗收門檻。

```sh
(
  set -e
  dir=".local/d131/paced-$(date +%s)"
  mkdir "$dir"
  echo "$dir"
  for offset in 0 7; do
    folder="$dir/offset-$offset"
    mkdir "$folder"
    for pass in b1 a1 a2 b2; do
      set -- --model .local/blackbear-full-fb9e3fb --audio .local/ice-speech/audio-check \
        --reference .local/ice-speech/reference.json --trial paced-once --tensor-ops \
        --int8-mlp --clip-offset "$offset"
      case "$pass" in
        b*) set -- "$@" --half-attention --int8-prefetch ;;
      esac
      echo "start $offset $pass"
      .local/d131/target/release/examples/blackbear_stream "$@" --output "$folder/$pass.jsonl"
      python3 -B tools/reference/blackbear_order.py --reference .local/ice-speech/reference.json \
        --plan .local/d131/plan.json "$folder/$pass.jsonl" > "$folder/$pass-report.json"
      echo "validated $offset $pass"
    done
  done
  python3 -B tools/reference/blackbear_order.py --reference .local/ice-speech/reference.json \
    --plan .local/d131/plan.json "$dir" > "$dir/comparison.json"
)
```

### 獨立重算

從原始檔核對每筆選字、派送與交付 P95。每組的分解欄依序為處理前阻塞、開始前其餘等待、聲學 GPU、解碼 GPU、命令編碼、命令等待扣掉 GPU、命令外處理，單位為 ms。每筆節省為 A 減 B，負數代表變慢。

```sh
python3 -B - .local/d131/paced-1797753810 <<'PY'
import json, math, sys
from pathlib import Path
from collections import Counter

root = Path(sys.argv[1])
report = json.loads((root/"comparison.json").read_bytes())
plan = json.loads(Path(".local/d131/plan.json").read_bytes())
seen = Counter()
for offset, result in report["offsets"].items():
    runs, pair = result["runs"], result["comparison"]
    print("offset", offset)
    first_wait = 0
    for tag in ("b1", "a1", "a2", "b2"):
        h, *rows = map(json.loads,(root/f"offset-{offset}"/f"{tag}.jsonl").read_bytes().splitlines())
        assert len(rows) == 30 and h["clip_offset"] == int(offset)
        kinds = {"partial":[], "final":[]}
        previous = 0
        for r in rows:
            for i,e in enumerate(r["events"]):
                item = plan["expected"][r["name"]][i]
                assert all(e[k] == v for k,v in item.items())
                if i == 0 and previous > e["due_ns"]:
                    first_wait += 1
                name = "final" if i+1 == len(r["events"]) else "partial"
                kinds[name].append(((e["end_ns"]-e["due_ns"]), r["name"], i, e["steps"],
                                    max(0,previous-e["due_ns"])/1e6,
                                    (e["end_ns"]-e["start_ns"])/1e6,e["decoder"]["gpu_ms"]))
                previous = e["end_ns"]
        assert [len(v) for v in kinds.values()] == [210,30]
        run = runs[tag]
        assert run["int8_calls"] == 153903 and run["half_attention_calls"] == 155672*tag.startswith("b")
        assert run["prefetch_calls"] == 38918*tag.startswith("b")
        assert sum(run[k]["steps"] for k in kinds) == 2009
        for k,v in kinds.items():
            ns,*record = sorted(v)[math.ceil(.95*len(v))-1]
            assert run[k]["p95_ns"] == ns and run[k]["late"] == sum(x[0] > 640000000 for x in v)
            print(tag, k, ns/1e6, run[k]["late"], *record)
        totals = {k:sum(run[g]["totals_ms"][k] for g in kinds) for k in run["final"]["totals_ms"]}
        print(tag, "peak/setup",run["peak_mib"],*(round(ms,2) for ms in run["setup_ms"].values()),
              "totals", *(round(totals[k],3) for k in ("encoder_gpu","decoder_gpu","decoder_encode")),
              round(totals["decoder_wait"]-totals["decoder_gpu"],3),round(totals["service"],3))
    print("first blocked", first_wait)
    for kind in ("partial","final"):
        a,b = ([runs[arm+t][kind]["p95_ns"] for t in "12"] for arm in "ab")
        saved = [x-y for x,y in zip(a,b,strict=True)]
        diff = abs(a[0]-a[1])
        check = pair[kind]
        assert check["saved_ms"] == [n/1e6 for n in saved] and check["repeat_delta_ms"] == diff/1e6
        assert check["passed"] == (min(saved)>diff and (kind=="final" or max(check["late_delta"])<=0))
        print(kind, check, [round(100*d/x,3) for d,x in zip(saved,a,strict=True)])
    print("peak delta",pair["peak_delta_mib"])
    for group,stats in pair["groups"].items():
        for i,s in enumerate(stats):
            p=s["parts_ms"]
            assert abs(sum(p.values())-s["saved_ms"]) < 1e-6
            print(group, i+1, s["events"],s["slower"],round(s["saved_ms"],3),
                  *(round(p[k],3) for k in ("busy","other_wait","encoder_gpu","decoder_gpu")),
                  round(p["encoder_encode"]+p["decoder_encode"],3),
                  round(p["encoder_wait_minus_gpu"]+p["decoder_wait_minus_gpu"],3),
                  round(p["outside_commands"],3))
    for name, records in pair["tails"].items():
        for i,row in enumerate(records):
            if row["saved_ms"] < 0:
                seen[name] += 1
                print("loss", name, i+1, round(row["saved_ms"],3),
                      *(round(row["parts_ms"][k],3) for k in ("encoder_gpu","decoder_gpu")))
print("D130 eight", [(name,seen[name]) for name in plan["slower"]])
print("passed", report["passed"])
PY

python3 -B - .local/d131/paced-1797753810 <<'PY'
import sys,json
from pathlib import Path
from statistics import median
root=Path(sys.argv[1])
p=json.loads(Path(".local/d131/plan.json").read_text())
r=json.loads((root/"comparison.json").read_text())
for key,names in (("D130",p["slower"]),("short",p["short"]),("long",sorted(set(p["expected"])-set(p["short"])))):
    print(key)
    records = {name:[e for o in ("0","7") for e in r["offsets"][o]["comparison"]["tails"][name]] for name in names}
    losses = [v for rows in records.values() for v in rows if v["saved_ms"]<0]
    print("losses", len(losses), "encoder_gpu slower",sum(v["parts_ms"]["encoder_gpu"]<0 for v in losses),
          "decoder_gpu faster",sum(v["parts_ms"]["decoder_gpu"]>0 for v in losses))
    print("paired median", [round(median(row[i]["saved_ms"] for row in records.values()),3) for i in range(4)])
    if key=="D130":
        for name,rows in records.items():
            print(name, *(round(row["saved_ms"],3) for row in rows),
                  sum(row["saved_ms"] < 0 for row in rows),
                  sum(row["parts_ms"]["encoder_gpu"] < 0 for row in rows))
PY

PYTHONPATH=tools python3 -B - .local/d131/paced-1797753810 <<'PY'
import json,sys
from pathlib import Path
from reference.blackbear_paced import delivery_parts
from reference.blackbear_profile import delays, PER_MS

def partials(path):
    _, *clips = map(json.loads, path.read_bytes().splitlines())
    table, prev = {}, 0
    for clip in clips:
        for i,e in enumerate(clip["events"]):
            e["delays"] = delays(e,prev,0)
            if i+1 < len(clip["events"]):
                table[clip["name"],i] = (e["delays"]["delivery"]/PER_MS,e["steps"],delivery_parts(e))
            prev = e["end_ns"]
    return table

for offset in (0,7):
    print("offset",offset)
    a,b = (partials(Path(sys.argv[1])/f"offset-{offset}"/f"{tag}.jsonl") for tag in ("a1","a2"))
    for group in (a,b):
        k = sorted(group,key=lambda k:group[k][0])[199]
        x,y = a[k],b[k]
        delta = {key:value-y[2][key] for key,value in x[2].items()}
        print(k, x[1], round(x[0],3), round(y[0],3), {key:round(v,3) for key,v in delta.items()})
    for low,high in ((1,1),(2,8),(9,160)):
        keys = [k for k in a if low<=a[k][1]<=high]
        ds = [a[k][0]-b[k][0] for k in keys]
        print(low,high,len(keys),sum(v>0 for v in ds),round(sum(ds)/len(ds),3))
        for component in ("busy", "other_wait", "encoder_gpu", "decoder_gpu", "decoder_encode",
                          "decoder_wait_minus_gpu", "encoder_encode", "encoder_wait_minus_gpu", "outside_commands"):
            deltas = [a[k][2][component] - b[k][2][component] for k in keys]
            print(component,round(sum(deltas)/len(ds),4))
PY
```

### 回歸檢查

沿用上方的 Cargo 參數。另依各次紀錄重算 D118 至 D130 的本機報表。

```sh
(
  export BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2"
  cargo test "$@" -p openformosa-rs-runtime --features blackbear-validation --lib \
    blackbear::tests::attention_matrix_parity -- --ignored --exact --nocapture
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

| 案例 | 實際結果 | 判定 |
|---|---|---|
| V06 選字與派送 | 四組完整語料共 960 筆、四組整合測試均通過。原速 1,920 筆選字、字幕、工作量與預期派送皆相符 | 通過 |
| V09 交付 | 四對結尾達標，原順序兩對暫定未超過重跑差，沒有新增逾時 | 未達雙項門檻 |
| Rust 回歸 | 預設與驗證建置各 262 通過、98 忽略，全功能 272 通過、107 忽略。其中指定的完整語料及整合測試已另行執行 | 通過 |
| 格式與 Clippy | 格式通過，Clippy 僅有既存的 `crates/runtime/src/graph/batch.rs:171` 常數分塊建議 | 通過 |
| 報表與工具 | 130 項 Python 測試通過，D118 至 D130 的本機報表重算一致。D131 分組、八趟報表與完整比較逐位元組一致，獨立重算確認三項通過、一項未達 | 通過 |
| 交接與發行 | 61 份文件連結與編號、178 個 Cargo 套件、419 個公開檔案及 38 項排除規則檢查通過。發行清單與工作區路徑一致 | 通過 |

## 留給下一位

先沿用上述原始紀錄，固定 `mixed-02` 第 9 號包及 `mixed-00` 第 14 號包，逐筆還原各自的音訊與已提交字幕，再擴至所有暫定，分開 1 步、2–8 步與 9 步以上。參考 [D124](2026-12-20-blackbear-head-windows.md) 和 [D127](2026-12-20-blackbear-host-encode.md) 的命令計時，在同一份權重上先做相同設定重跑，再對同一輸入交錯跑 ABBA 與 BAAB。每次還原狀態，固定送入間隔，核對選字，再分開報解碼 GPU、主機命令編碼、等待扣除 GPU 和其餘時間。先查對照波動是否縮小，以及兩種順序下雙開節省能否高於同設定重跑差。

這個診斷只能定位時間差。若找到可重現的改善，回到兩輪原速門檻，仍需兩種字幕都達標並檢查記憶體代價。此次只在一台 M5 Max 驗證。輪替起點沒有打散所有相鄰錄音，也未測跨裝置、新語料與長時間連續輸入。回退可省略 `--clip-offset`，移除 `--half-attention --int8-prefetch` 回到 INT8 MLP 對照。
