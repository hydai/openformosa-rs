# 2026-12-20．I13 BlackBear 固定設定與字幕草稿

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D133](../decisions.md)

## 對照與目的

從 `7cb6ddc` 接續。[D132](2026-12-20-blackbear-interleaved.md) 在同一組 FP16 投影之間插入兩次對照後，首個單列命令多等約 7 ms。[D131](2026-12-20-blackbear-playback-order.md) 八趟原速回放達到暫定交付 P95 的 88 次觀察，去重後只有 23 個位置，全部在六段混講。先把這些位置固定，避免用本輪最慢的結果挑樣本。再測上一包的暫定文字能幫本包少做幾次逐步解碼。

沿用既有需求和[事前驗收](../validation.md)。順序為 P0 固定設定，P1 草稿命中率及批次驗證，P2 聲學前綴重用，P3 FP16 詞表和注意力投影擇一，P4 分解 Mamba 耗時。實驗限 macOS Rust 測試，正式 CLI、MCP、模型和輸出規則維持原狀。

## 實作與選擇

- [固定回放](../../crates/runtime/src/blackbear/fixed.rs)以獨立程序執行每一趟。先驗證錄音和模型，再建立國語、臺語兩個工作階段。每段重設狀態，30 段沿用同一條音訊時鐘，16 kHz 單聲道 PCM16，每包 640 ms。完整包發暫定字幕，最後另做結尾解碼。所有組別都保留 FP32 預填、每 32 個權重一個比例的 INT8 MLP，禁用 CPU 回退、Split-K 和合併派送。
- 以 [D117](2026-12-19-blackbear-prefix.md) 逐筆核對完整輸入、首次分數、含停止 ID 的選字、字幕、聲學列數與派送。每步單列檢查 87 次 INT8 投影與 469 次派送。分開記錄提交至 GPU 開始、GPU 執行和結束至返回。等待本來就包含 GPU 執行。主機交付從音訊到期算到該筆返回，啟動不計入。到期前先產生草稿，回傳後才計算命中和寫檔，這些工作仍可能占用下一包的間隔。
- [統計工具](../../tools/reference/blackbear_fixed.py)複核錄音順序、連續時鐘、選字和工作量。慢位置依 D132 表固定，另列上一包只有預填、本包出現單列的 24 筆。兩組各自統計，不能把前一包沒有單列的現象歸給全部慢更新。
- [草稿來源](../../crates/runtime/src/blackbear/fixed.rs)是上一包暫定文字。原有解碼只強制帶入已確認字幕至最後一個標點。兩段比對時保留標點、大小寫與空白，完全相符才移除強制前文。重新斷詞後從第一個 ID 開始連續比較，遇到不同或 EOS 即停，首包及結尾不使用草稿。跨趟重複只用來驗證一致性。
- [驗證器](../../crates/runtime/src/graph/draft.rs)用一次因果解碼同時產生 2–8 列選字。[Metal 投影](../../crates/runtime/src/ops/mlp_int8.metal)在每個 SIMD 群組重用同一份 FP32 或 INT8 權重，保留原有的逐列加總順序。預填已確認首 ID，第 i 列核對下一個 ID，末列提供後續第一步。整批採用或退回原始逐步解碼。額外保留七層卷積和 SSM 的備份，K/V 依位置覆寫。
- [草稿實驗](../../crates/runtime/src/blackbear/draft.rs)只測暫定字幕。從首包重建 210 筆相同輸入，再比較逐步與草稿解碼。完整預填向量在計時前建立，計時含草稿斷詞、解碼器重設、預填、讀回、選字、退回重算及文字解碼。比對摘要、聲學計算、排隊與寫檔不計入。自訂計時與原速交付分開判讀。

## 重跑方式

Apple M5 Max，從根目錄按 [D122](2026-12-20-blackbear-int8-stages.md#重跑方式)準備完整授權快照、D114 音訊及 D117 對照。模型 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游 `504dd66659859d184ad48d6aa502c74898298830`。參考與對照 SHA-256 分別為 `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763` 和 `4f98403d84294707314a6bd4f70ab88e8cb7872ff8b189a2cb7ed312d825a7c2`。原始資料與紀錄留在忽略目錄。測速時每次只跑一個程序。以下使用同一個 shell，請替換本機帶時間的檔名。

```sh
mkdir -p .local/d133
export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
reference=.local/ice-speech/reference.json
set -- --release --locked --offline --config "build.build-dir=\"$PWD/.local/d133/build\"" \
  --target-dir .local/d133/target -p openformosa-rs-runtime --features blackbear-validation --lib
fixed_passes() {
  export BLACKBEAR_FIXED_DIR="$1"
  shift
  for tag in "$@"; do
    BLACKBEAR_FIXED_RUN="$tag" cargo test --release --locked --offline \
      --config "build.build-dir=\"$PWD/.local/d133/build\"" --target-dir .local/d133/target \
      -p openformosa-rs-runtime --features blackbear-validation --lib \
      blackbear::decode_bench::fixed::paced -- --ignored --exact --nocapture || return 1
  done
}
out="$PWD/.local/d133/run-$(date +%s)"
fixed_passes "$out/fixed" a1 b1 b2 a2
python3 -B tools/reference/blackbear_fixed.py --reference "$reference" \
  --baseline "$BLACKBEAR_FULL_PREFILL" "$out/fixed"
```

## P0 固定設定

本輪資料在 `.local/d133/fixed-1797761006/`。四個獨立程序共用測試檔 SHA-256 `25407fc9686b2cf31f075d950b6cbec738de7c06dfcb2ffa90349efe6b68cc57`，當時只含 A 和 B。兩組皆持有 297 MiB 的 FP16 注意力權重。A 僅用 INT8 MLP，B 另開 FP16 注意力投影與 K/V 預取。後續加入草稿核心、前綴及詞表測試，A、B 的當時計時保留原始紀錄。每趟設備都是 Metal，使用 TensorOps 預填。驗證快照 1,817–7,821 ms、建模 604–906 ms、建工作階段 16–19 ms，均在起算前完成。

下表單位為 ms。「首步等待」只看預填結束後的第一個單列命令，由提交到 GPU 開始。前三個數值欄取固定 23 筆，最後兩個分別取當趟全部 210 筆暫定和 30 筆結尾。

| 趟次 | 首步等待中位數／P95 | 後續單列 GPU 合計平均 | 平均解碼 | 暫定交付 P95 | 結尾交付 P95 |
|---|---:|---:|---:|---:|---:|
| A1 | 0.267／0.352 | 102.69 | 163.57 | 209.64 | 433.62 |
| B1 | 0.284／0.373 | 85.85 | 144.51 | 195.52 | 394.43 |
| B2 | 0.209／0.306 | 85.80 | 138.94 | 184.59 | 358.86 |
| A2 | 0.192／0.241 | 102.99 | 152.18 | 191.41 | 397.05 |

- 四趟 960 次輸出、8,036 步均符合對照，暫定逾 640 ms 為零。固定位置共 92 次觀察，首步等待沒有一次達 7 ms。D132 的交錯測試不足以支持在原速串流加入 GPU 保活。
- 各趟另有 24 筆前一包只有預填，首步等待中位數按表格順序為 12.54、11.77、8.80、6.43 ms。這 96 次觀察都低於當趟暫定交付 P95。
- 雙開組的後續單列 GPU 每筆平均省 16.84／17.19 ms。暫定交付 P95 省 14.12／6.82 ms，小於對照重跑差 18.23 ms。不能只憑局部 GPU 改善啟用預設值。

## P1 草稿與驗證

四趟對每個位置的草稿長度與命中數完全相符，只計一次。210 筆暫定中，146 筆有候選，連續命中共 949 個 ID，中位數 3，97 筆至少命中 4 個，54 筆至少命中 8 個。23 筆固定慢更新中位數 13，22 筆至少命中 8 個。若事先知道第一個不符的位置，每筆以至多一次、最多八列的批次代替相同數量的單列呼叫，最多可少 619／1,382 次呼叫（44.79%）。這個上限扣掉一次批次呼叫，尚未計入失敗或每次批次的實際成本。

先執行以下測試。若任何輸入、第一步分數、選字、字幕、拒絕後的狀態或完整接受後的狀態不符，測試會中止。每種寬度均使用 `mixed-02` 第 9 包，刻意改錯最後一個 ID，再核對有效範圍的 58 個狀態緩衝區。全體先驗證一次，再交替以 ADDA、DAAD 量測。只有通過初篩後才跑此項。

```sh
cargo test "$@" blackbear::decode_bench::interleaved::draft::verify_partials \
  -- --ignored --exact --nocapture
```

本次 `.local/d133/draft-1797761883443.jsonl` 使用的測試檔 SHA-256 為 `0a503cba7aacad08ae65ab65b0481957adfea67cf41a7a8cac299027215dcd0d`。兩種組序各 105 筆。下表同一列斜線左右為該組的兩次配對，單位為每筆平均 ms。兩次皆須超過對照重跑差，事後分組只解釋原因。

| 位置與指標 | 逐步 | 草稿 | 節省 | 對照重跑差 |
|---|---:|---:|---:|---:|
| 全部 210 筆解碼 | 76.185／76.175 | 60.940／60.989 | 15.245／15.186 | 0.010 |
| 全部 210 筆 GPU | 72.325／72.357 | 57.561／57.644 | 14.764／14.713 | 0.032 |
| 固定 23 筆解碼 | 150.827／150.365 | 109.087／109.118 | 41.740／41.247 | 0.461 |
| 接受 109 筆解碼 | 106.571／106.566 | 75.091／75.252 | 31.480／31.314 | 0.005 |
| 拒絕 20 筆解碼 | 71.094／70.913 | 81.829／81.725 | −10.735／−10.812 | 0.181 |
| 跳過 81 筆解碼 | 36.551／36.577 | 36.740／36.675 | −0.188／−0.098 | 0.026 |

- 先驗證 210 筆，再計時 840 筆。七種寬度的錯誤注入、恢復重試及接受結果都符合逐步執行。兩次配對平均解碼縮短 20.01%／19.94%，GPU 縮短 20.41%／20.33%。固定 23 筆全數接受，解碼縮短 27.67%／27.43%。
- 210 筆中實際送驗 129 批，接受 109 批共 681 個 ID。預填以外的命令由 1,382 次降至 850 次（701 次單列、129 次驗證、20 次回復）。每次拒絕還要把原本的逐步解碼全部做完。每個驗證工作區保留七組狀態備份和八列分數空間，兩組都用同一個驗證工作區。沒有測程序峰值。
- 這是相同輸入連續重播的結果。30 段原速實驗的文字草稿只用於比對，當時並未把批次驗證接上串流。不能以此報告原速字幕也快 20%。

```sh
python3 -B tools/reference/blackbear_fixed.py --reference "$reference" \
  --baseline "$BLACKBEAR_FULL_PREFILL" --blocks .local/d133/draft-1797761883443.jsonl "$out/fixed"
```

## P2 與 P3 的原速對照

P2 的 C、R 都只保留 INT8 與原始權重，R 只在暫定字幕重用之前完全相同的指令和音訊列。新增的聲學向量、助理標記和文字仍重算。P3 的 B、V 都用 INT8 和每步 22 次 K/V 預取。B 使用 297 MiB 的 FP16 注意力副本，每步讀 88 次。V 改為 336.75 MiB 的 FP16 詞表，每步讀一次。這是額外權重容量，未推算程序峰值。

先以[狀態測試](../../crates/runtime/src/blackbear/prefix_bench.rs)檢查跨 256 列、相鄰串流、取消、重設、多包、重播與完整結尾。一般 Metal 及 TensorOps 各驗證 46 個 FP32 邊界，延後保存驗證 42 個，TensorOps 的 INT8 組另驗證 46 個。有效範圍內的 22 層 K/V、7 層卷積及 SSM 全部逐位相符。

```sh
cargo test "$@" blackbear::decode_bench::prefix_bench::checkpoint_state \
  -- --ignored --exact --nocapture
fixed_passes "$out/prefix" c1 r1 r2 c2
python3 -B tools/reference/blackbear_fixed.py --reference "$reference" \
  --baseline "$BLACKBEAR_FULL_PREFILL" --pair prefix "$out/prefix"
fixed_passes "$out/head" b1 v1 v2 b2
python3 -B tools/reference/blackbear_fixed.py --reference "$reference" \
  --baseline "$BLACKBEAR_FULL_PREFILL" --pair head "$out/head"
```

### P2．INT8 加聲學前綴

資料在 `.local/d133/pairs-1797762491/prefix/`。每趟 240 筆輸出和 2,009 步均與 D117 相符，暫定逾時為零。R 每趟 180 筆重用 10,640 列，30 次結尾一律從頭解碼。時間單位為 ms。

| 趟次 | 固定 23 筆平均預填 GPU | 固定 23 筆平均解碼 | 暫定交付 P95 | 結尾交付 P95 |
|---|---:|---:|---:|---:|
| C1 | 38.11 | 170.77 | 223.16 | 401.13 |
| R1 | 28.08 | 152.08 | 206.69 | 395.70 |
| R2 | 32.97 | 175.91 | 239.08 | 439.50 |
| C2 | 41.80 | 177.06 | 226.93 | 450.35 |

- 暫定交付 P95 先省 16.47 ms，反向多花 12.15 ms，對照重跑差 3.78 ms。結尾省 5.42／10.86 ms，均低於重跑差 49.23 ms。兩項都未達標。
- 在相同 23 筆上，兩方向平均預填 GPU 省 10.04／8.83 ms。反向的聲學處理、單列 GPU、解碼器其餘時間卻分別多 4.26、5.86、1.82 ms，平均交付多 2.59 ms。全體 210 筆平均交付兩方向各省 9.21、2.01 ms。這些是配對平均值，不能用來加總解釋不同位置的 P95。

### P3．固定預取，選擇 FP16 投影

資料在 `.local/d133/pairs-1797762491/head/`。四趟各 240 筆輸出和 2,009 步均符合 D117，暫定逾時為零。各趟均預取 38,918 次。B 每趟有 155,672 次半精度注意力投影，V 每趟有 1,769 次半精度詞表投影。P2 與 P3 的八趟驗證快照為 1,774–2,354 ms，建模 594–645 ms，工作階段 13–15 ms，分開計時。

| 趟次 | 固定 23 筆平均後續單列 GPU | 固定 23 筆平均解碼 | 暫定交付 P95 | 結尾交付 P95 |
|---|---:|---:|---:|---:|
| B1 | 90.17 | 165.46 | 227.24 | 416.38 |
| V1 | 90.45 | 163.10 | 217.61 | 373.83 |
| V2 | 85.77 | 140.02 | 194.96 | 391.20 |
| B2 | 86.59 | 143.86 | 191.49 | 384.85 |

換成詞表後，暫定交付 P95 省 9.63／−3.47 ms，結尾省 42.54／−6.35 ms。對照重跑差分別是 35.75、31.52 ms。兩項都未達標。在固定 23 筆上，含首步的單列 GPU 合計平均只省 −0.23／0.87 ms。第一對平均交付省 6.70 ms，其中 4.57 ms 來自沒有修改的聲學處理。增加 39.75 MiB 權重副本未換得穩定交付改善。

## P4．Mamba 分項

沿用 [D122](2026-12-20-blackbear-int8-stages.md) 的測量方法和原版 INT8 控制組，將位置改為 D132 的 23 筆。這一輪不使用草稿、前綴重用、FP16 或預取。完整重建各段從首包到最後一個目標的歷史，僅在指定位置量單列。以下的原始追蹤檔沿用 D122 資料夾。

```sh
export BLACKBEAR_TAIL_POSITIONS="$PWD/.local/d133/positions.json"
python3 -B -c 'import json; from tools.reference.blackbear_fixed import TAIL; print(json.dumps(sorted(TAIL)))' \
  > "$BLACKBEAR_TAIL_POSITIONS"
cargo test "$@" blackbear::decode_bench::int8_stages::replay_partials \
  -- --ignored --exact --nocapture
python3 -B tools/reference/blackbear_int8_stages.py --reference "$reference" \
  --positions "$BLACKBEAR_TAIL_POSITIONS" --baseline "$BLACKBEAR_FULL_PREFILL" \
  .local/d122/stages-1797763715369.jsonl
```

八趟各重建六段的 70 筆暫定、801 步，目標位置各有 376 步單列。無計數器時，FP32 的單列 GPU 平均 10.097／10.346 ms，INT8 為 6.721／6.696 ms。開啟計數器後，兩方向共 752 步 INT8，每步所有計時派送合計平均 7.428 ms。計數器改變編碼邊界，下表百分比只以計時派送總和為分母。

| INT8 解碼項目 | 平均每步 ms | 派送時間占比 |
|---|---:|---:|
| MLP | 1.858 | 25.02% |
| 注意力投影 | 1.580 | 21.27% |
| 詞表 | 1.195 | 16.08% |
| 注意力與旋轉位置編碼 | 1.004 | 13.51% |
| Mamba 投影 | 0.922 | 12.42% |
| Mamba 卷積與掃描 | 0.098 | 1.32% |
| 其他 | 0.771 | 10.38% |

X、Z 投影平均每步 0.518 ms，輸出投影 0.270 ms，合計占 Mamba 投影的 85.51%。因此追加[單列 FP16 投影](../../crates/runtime/src/ops/decode_probe.rs)候選。兩組都載入額外的 21 個矩陣（189 MiB），候選只在單列讀取。B、C、dt 投影、累加與遞迴狀態維持 FP32。每層驗證實際綁定的來源、形狀和順序，且保留每步 87 次 INT8 MLP 投影。

```sh
cargo test "$@" blackbear::decode_bench::int8_stages::half_mamba \
  -- --ignored --exact --nocapture
python3 -B tools/reference/blackbear_int8_stages.py --mamba --reference "$reference" \
  --positions "$BLACKBEAR_TAIL_POSITIONS" --baseline "$BLACKBEAR_FULL_PREFILL" \
  .local/d133/stages-1797763956918.jsonl
```

追加測試執行檔 SHA-256 為 `0964a757fc993541d67ca7eaaf11d585ba87fb9c96b0123e04b3cf5b6f12c669`。先核對 INT8 與候選在 30 段錄音的 480 次輸出。與 D117 的首步分數、完整選字、字幕和步數相符後，再跑固定位置。原始 P1、P2、P3 與 P4 計數器實驗沒有在加入 FP16 Mamba 候選後重新計時，各組都使用當時同一個執行檔做對照。

| 指標 | INT8 | INT8 加 FP16 Mamba | 節省 | 對照重跑差 |
|---|---:|---:|---:|---:|
| 376 步平均單列 GPU（ms） | 6.749／6.697 | 6.327／6.355 | 0.422／0.342 | 0.052 |
| 23 筆平均解碼（ms） | 152.93／150.86 | 144.95／146.18 | 7.99／4.68 | 2.07 |

兩項通過定點門檻。單列 GPU 省 6.25%／5.10%，整筆解碼省 5.22%／3.10%。這一輪沒有測原速交付。草稿改變實際執行的單列次數，以上改善幅度不可直接與 P1 相加。

## 驗證摘要

| 驗收 | 結果 | 判定 |
|---|---|---|
| V06 輸入、輸出與工作量 | P0、P2、P3 共 12 趟，2,880 筆輸出與 24,108 步相符，2,520 筆暫定皆未超過 640 ms | 通過 |
| V09 固定設定 | 慢位置無持續首步等待，未加入背景工作 | 未重現 |
| V06、V09 草稿 | 全批接受及刻意拒絕的狀態一致，平均解碼與 GPU 時間通過雙向門檻 | 通過定點測試 |
| V09 聲學前綴與詞表 | 正確性通過，兩項原速交付都未通過雙向門檻 | 保留在測試建置 |
| V06、V09 Mamba | 先核對 480 筆，再量 23 個位置，單列 GPU 與整筆解碼均通過 | 通過定點測試 |
| V09 草稿與 Mamba 原速交付 | 兩組尚未整合進正式串流，也未量長串流、程序峰值或其他裝置 | 未測 |

本機使用 Rust 1.100.1、Python 3.15.3、OpenCV 5.1.0。預設工作區 264 項通過、103 項忽略。全功能工作區 274 項通過、112 項忽略。實機實驗另行執行。Python 145 項通過。格式通過，Clippy 只有 [batch.rs 既有分塊建議](../../crates/runtime/src/graph/batch.rs#L171)。

```sh
cargo fmt --all -- --check
cargo test --release --locked --offline --workspace --all-targets
cargo test --release --locked --offline --workspace --all-targets --all-features
cargo clippy --release --locked --offline --workspace --all-targets --all-features
python3 -B -m unittest discover -s tools
python3 -B tools/check_plan.py
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
```

## 留給下一位

先在驗證建置將一次草稿驗證接到真實暫定字幕路徑，讓當次結果決定下一包前文。原有結尾完整重算。依 D131 原順序及左移七段各跑兩方向，追蹤 20 個拒絕位置的額外等待、緊鄰末包的阻塞、峰值與暫定逾時。另以獨立對照測試 FP16 Mamba，不要先與草稿同開。啟用前還需更多講者、長音檔、跨裝置與非固定資料集的正確性驗證。現在省略這些手動測試即可維持原始推論路徑。
