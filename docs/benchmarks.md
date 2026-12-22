# 六款模型的推論效能

[繁體中文首頁](../README.md#效能) · [English README](../README.en.md#performance) · [重跑方式](#重跑方式)

以下整理同一台 Apple M5 Max（128 GiB、macOS 26.7.3）上各輪已驗證的結果。兩邊載入相同版本的權重，使用[花蓮示範](../README.md#花蓮示範)的文字、圖片或音檔。每次處理一筆請求，各暖機 2 次，再交替先後順序測 8 輪。

表中是單次請求的中位耗時，單位為毫秒，越低越好。**倍率 = PyTorch 中位耗時 ÷ Rust 中位耗時**，用未四捨五入的數值計算。計時包含前處理、推論、解碼及 V2 的浮水印，排除程序啟動、權重驗證與載入、檔案讀寫及 WAV 編碼。

## CPU

| 模型 | PyTorch (ms) | Rust (ms) | 倍率 |
|---|---:|---:|---:|
| Barbet 1B | 625.7 | 319.6 | 1.96× |
| BlackBear-Flash | 218.5 | 118.6 | 1.84× |
| BlackBear-ASR | 4,127.8 | 1,730.3 | 2.39× |
| SikaDeer OCR | 3,049.6 | 2,766.7 | 1.10× |
| BlueMagpie V1 | 5,871.7 | 4,949.7 | 1.19× |
| BlueMagpie V2 | 9,546.9 | 1,648.0 | 5.79× |

## GPU

| 模型 | PyTorch MPS (ms) | Rust Metal (ms) | 倍率 |
|---|---:|---:|---:|
| Barbet 1B | 136.8 | 109.6 | 1.25× |
| BlackBear-Flash | 33.7 | 25.3 | 1.33× |
| BlackBear-ASR | 1,655.4 | 708.8 | 2.34× |
| SikaDeer OCR | 709.8 | 592.3 | 1.20× |
| BlueMagpie V1 | 2,015.3 | 1,605.6 | 1.26× |
| BlueMagpie V2 | 271.0 | 184.7 | 1.47× |

GPU 組包含各自留在 CPU 的工作。PyTorch 在計時前後同步 MPS。Rust 的 Flash 和兩款 BlueMagpie 在這台 Mac 上自動選用 Metal 4 TensorOps。兩款合成模型啟用 16×32 分塊，V2 另將 CPU 音色取樣與文字編碼並行。

## 比較條件

| 模型 | 每次請求的輸入與設定 |
|---|---|
| Barbet 1B | 「搭上開往花蓮的火車，窗外的」，原文續寫，greedy 生成 8 個 token |
| BlackBear-Flash | [V2 語音](demos/bluemagpie-v2.wav)，2.68 秒、16 kHz、國語，串流 CTC |
| BlackBear-ASR | 同一段語音，增量編碼，無熱詞，暫定與最終輸出上限分別為 160、448 |
| SikaDeer OCR | [1160 × 392 告示](demos/hualien.png)，`--task text`，生成上限 96 個 token |
| BlueMagpie V1 | 「早安，今天我們一起去花蓮看海。」，空語者，種子 314159，10 步，CFG 2，最多 160 塊 |
| BlueMagpie V2 | 同一句，音色先驗，種子 17，8 步，CFG 2.5，單段，保留 AudioSeal |

語音辨識直接送入相同的 PCM 區塊，不等待實際播放。整段耗時無法推算首字或字幕延遲。生成任務要核對文字、token 或聲學工作量。這些短範例無法代表長錄音、長文、其他圖片尺寸或其他機型的結果。

### 語音試聽檔與測速的差別

模型的運算裝置由 `--device` 選擇，取樣使用的亂數由 `--rng` 選擇。兩個選項彼此獨立。Rust 預設使用 `--rng cpu`，保留既有種子的聲音。首頁試聽檔和上表 CPU 組使用這個預設值。

上表 GPU 組在 Rust 使用 `--device auto --rng mps`。V1 對應 PyTorch 2.15.0，兩邊都自然生成 24 塊（3.84 秒）。V2 對應 PyTorch 2.11.0，兩邊都生成 129 幀（2.58 秒）。[亂數比對與逐輪紀錄](records/2026-12-17-mps-rng.md)也記下例外。V2 換用種子 42 時，時長取整仍差 20 ms。等長不保證波形或音質相同。

<details>
<summary>預設亂數的 GPU 耗時與固定長度對照</summary>

上游在 GPU 上使用 MPS 亂數。Rust 保留預設亂數時，相同種子會得到不同的值。以下兩組自然生成的長度不同，故只列耗時。詳見[交換噪音的實驗](records/2026-12-17-speech-lengths.md)。

| 模型 | 時長（上游 → Rust） | PyTorch MPS (ms) | Rust Metal (ms) |
|---|---|---:|---:|
| V1 | 3.84 → 2.88 秒 | 2,064.1 | 1,235.5 |
| V2 | 2.58 → 2.68 秒 | 410.1 | 296.8 |

另一組保留 Rust 預設亂數，透過上限或指定時長控制工作量。V1 可能因上限而截短。以下是各自獨立測得的配對，請勿把不同實驗的單邊時間相除。

| 設定 | 裝置 | PyTorch (ms) | Rust (ms) | 倍率 |
|---|---|---:|---:|---:|
| V1 上限 18 塊 | CPU | 5,839.7 | 4,947.8 | 1.18× |
| V1 上限 18 塊 | GPU | 1,609.7 | 1,255.8 | 1.28× |
| V2 固定 2.68 秒 | CPU | 9,530.1 | 1,646.4 | 5.79× |
| V2 固定 2.68 秒 | GPU | 279.4 | 186.8 | 1.50× |

</details>

## M5 Max 長時間推論

[四組實機長測與重跑方式](records/2026-12-22-m5-soak.md)另計 MCP 往返與排隊。連續送件的 Barbet 和 V2 各測半小時，吞吐分別下降 0.23% 和 1.61%。四款模型並行一小時，各種請求的吞吐最大降幅為 3.80%，P95 最大增幅為 9.70%。以上變化均比較暖機後的前、後十分鐘。四條連線同時忙碌時，V2 全程 P95 為 1,277 ms，單獨送件的對照為 219 ms。

BlackBear 原速回放的暫定字幕 P95 為 263 ms，5,250 次全部趕上 640 ms 的更新間隔。另有 15 次結尾超過這個間隔。MCP 常駐八小時，反覆閒置與重載 48 輪，卸載後的程序實體占用為 641–656 MiB。整機睡眠喚醒未測。

## 硬體與執行選項

- Rust 的 Metal 後端需要 macOS 15 以上和相容的統一記憶體 GPU。Metal 4 TensorOps 另需 macOS 26 和相容的 GPU。`--rng mps` 需要 Metal，即使指定模型在 CPU 執行也一樣。
- 比對一般 Metal 時，Flash CLI 使用 `asr --device metal --no-tensor-ops`，兩款語音合成使用 `--device metal`。Flash 的 Core ML／ANE 實驗仍有輸出偏差，未納入表格。詳見[各階段限制](records/milestones.md)。
- 單次 CLI 執行會重新載入權重。要比較表中的常駐延遲，請用下方工具讓兩個模型都在記憶體中待命。

## 重跑方式

從工作區根目錄依[固定模型清單](sources.md)和[上游環境說明](records/2026-12-17-performance.md#準備上游環境)準備要比較的模型。測速程式包含 OCR，請先安裝 [OpenCV 5 和 pkg-config](sikadeer.md)。若只測部分模型，可縮短 `--models` 清單。GPU 自動選擇測試要求實際派送至上述 TensorOps 路徑。

```sh
cargo build --release --locked --features ocr --example readme_bench
export OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 RAYON_NUM_THREADS=4
python3 -B tools/reference/compare_demos.py \
  --models barbet flash blackbear sikadeer --backends cpu gpu \
  --warmup 2 --rounds 8
python3 -B tools/reference/compare_demos.py \
  --models v1 v2 --backends cpu --warmup 2 --rounds 8
```

GPU 自然合成要先單獨驗證上游取樣與原生測資，再執行計時。

```sh
python3 -B tools/reference/tts_rng.py --speech
cargo test --release --locked -p openformosa-rs-runtime --lib mps_rng -- --ignored
python3 -B tools/reference/compare_demos.py \
  --models v1 v2 --backends gpu --tts-auto --tts-mps-rng \
  --warmup 2 --rounds 8
```

<details>
<summary>重跑預設亂數與固定長度對照</summary>

```sh
python3 -B tools/reference/compare_demos.py \
  --models v1 v2 v1-capped v2-fixed --backends gpu --tts-auto \
  --warmup 2 --rounds 8
python3 -B tools/reference/compare_demos.py \
  --models v1-capped v2-fixed --backends cpu --warmup 2 --rounds 8
```

</details>

[測速工具](../tools/reference/compare_demos.py)每行輸出一筆 JSON。`round` 小於 0 代表暖機。每組最後一行的 `summary` 包含中位數、範圍、工作量核對與倍率。當 `matched` 為 `false` 時，`ratio` 為 `null`。

## 原始紀錄

- [六款模型初測](records/2026-12-17-performance.md)提供 Barbet、完整版 BlackBear、OCR GPU 及 V2 CPU 的數據，也保留早期一般 Metal 的合成對照。
- [Flash 優化](records/2026-12-17-flash-optimizations.md)提供 Flash 兩列及首段延遲。另測 144 對，MPS 與 Rust 的中位耗時為 33.1 與 25.0 ms。
- [常駐優化](records/2026-12-17-resident-optimizations.md)提供 OCR CPU、V1 CPU 及兩款合成模型的預設亂數 GPU 對照。
- [MPS 取樣實測](records/2026-12-17-mps-rng.md)提供兩款合成模型在 GPU 使用相同隨機輸入的自然長度與耗時。
- 完整版 BlackBear 另以 30 段語音量測[原速字幕積壓](records/2026-12-19-blackbear-profile.md)、[單步派送與 K/V 預取](records/2026-12-19-blackbear-stages.md)、[INT8 解碼](records/2026-12-19-blackbear-quant.md)和[跨字幕前綴重用](records/2026-12-19-blackbear-prefix.md)。[GPU 選字與提前編碼](records/2026-12-19-blackbear-selection.md)另用兩筆固定解碼輸入初篩，未能穩定加速。[TensorOps](records/2026-12-19-blackbear-paced.md) 和[一般 Metal](records/2026-12-19-blackbear-metal-paced.md) 的原速交付對照都用同一份 Rust 程式，保留每次暫定字幕。INT8 在兩個後端的暫定與結尾交付都達標，前綴重用僅在一般 Metal 的暫定交付達標。[TensorOps 滿 64 列才保存](records/2026-12-19-blackbear-tile-prefix.md)每趟少保存 112 次，交付 P95 未穩定改善。上表的上游對照仍使用 FP32。
- [BlackBear INT8 解碼分項](records/2026-12-20-blackbear-int8-stages.md)把 17 筆慢更新和完整 30 段原速回放分開測量。TensorOps 的暫定交付 P95 兩方向分別下降 25.08% 和 22.94%，程序峰值多 736–742 MiB。開啟計數器後，MLP 占單列派送時間的比例從 49.21% 降至 25.09%。
- [BlackBear FP16 詞表輸出](records/2026-12-20-blackbear-half-head.md)在兩組都啟用 INT8 MLP 和 TensorOps 的情況下，只替換單列的最後一次投影。17 筆慢更新的 GPU 每步快 0.65–0.75 ms。30 段原速回放的暫定交付 P95 下降 8.33% 和 3.79%，結尾未達雙向改善門檻，程序峰值多 331–336 MiB。僅供驗證。
- [BlackBear 詞表副本與 Metal 命令](records/2026-12-20-blackbear-head-windows.md)在八段混講上以相同常駐權重比較兩種投影。17 個慢更新的平均單步 GPU 快 7.77%–9.18%，呼叫時間快 5.09%–8.57%。1 ms 末包交付有兩次快、兩次慢。這是帶計時的定位實驗，整批交付仍依上一項判讀。
- [BlackBear INT8 單列間隔](records/2026-12-20-blackbear-int8-idle.md)固定八段的前兩包，改變首包前與兩包間的等待。若長時間沒有執行單列，下一次提交到 GPU 啟動的時間會增加。另查四趟 30 段原速紀錄，每趟 24 筆前包僅預填、本包有單列的暫定都低於該趟交付 P95。
- [BlackBear FP16 注意力投影](records/2026-12-20-blackbear-half-attention.md)維持 INT8 MLP、FP32 詞表及完整預填。17 筆慢更新的單列 GPU 每步省 7.95%–8.15%。30 段原速暫定交付 P95 降低 5.06% 和 2.30%，結尾兩趟的節省均小於對照波動。峰值多約 289–297 MiB。僅供驗證。
- [BlackBear 短末包命令編碼](records/2026-12-20-blackbear-host-encode.md)分開測量持有副本和切換投影。固定 1 ms 末包，共用同一份模型切至 FP16，四對解碼 GPU 各省 6.96%–8.73%，主機編碼時間沒有穩定增加。等待上筆使交付改善未通過同模型對照。只用兩段錄音定位，完整語料仍採 D126 結論。
- [BlackBear INT8 MLP 合併派送](records/2026-12-20-blackbear-fused-mlp.md)每步單列從 469 次派送降至 411 次，固定 17 筆的單列 GPU 省 2.10%–2.51%。30 段原速暫定交付 P95 正序快 16.65 ms、反序慢 0.94 ms。結尾省 42.65 與 1.57 ms，反序低於重跑差 11.44 ms。保留為驗證選項。
- [BlackBear INT8 與 K/V 預取](records/2026-12-20-blackbear-int8-prefetch.md)每步單列預取 22 次。四趟原速皆無字幕差異或逾時。結尾交付 P95 正反序省 24.79 與 41.58 ms，通過雙向門檻。暫定省 15.23 與 3.54 ms，反序低於對照波動 5.77 ms。僅供驗證。
- [BlackBear 單列 FP16 注意力投影與 K/V 預取](records/2026-12-20-blackbear-attention-prefetch.md)雙開相對 INT8 MLP 對照，30 段原速暫定交付 P95 由 201.00／202.74 降至 177.29／178.63 ms，結尾由 399.74／412.06 降至 352.69／342.48 ms。程序峰值多 287–291 MiB。八趟 1,920 筆字幕皆相符，結尾 P95 八趟落在同一筆。僅供驗證。
- [BlackBear 調換程序與錄音起點](records/2026-12-20-blackbear-playback-order.md)複測 FP16 注意力投影和 K/V 預取同開。四對結尾交付 P95 省 51.93–97.98 ms。原順序暫定省 19.13／14.44 ms，小於重跑差 24.58 ms，起點移七段後兩對達標。1,920 筆選字與字幕皆相符，程序峰值多 295–304 MiB。維持驗證選項。
- [BlackBear 固定輸入交錯解碼](records/2026-12-20-blackbear-interleaved.md)共用模型逐筆重播 210 筆暫定。FP16 注意力投影與 K/V 預取同開，單列 GPU 每步省 1.04–1.12 ms，平均每筆解碼省 1.74–6.39 ms。9 步以上兩種順序平均省 11.56／6.64 ms，2–8 步有一組平均慢 1.87 ms。不含聲學和排隊，原速交付仍採 D131。
- [BlackBear 固定設定與字幕草稿](records/2026-12-20-blackbear-draft.md)以原速回放重查 23 個慢位置，首個單列命令的等待皆不到 7 ms。另在相同 210 筆輸入上，以前一包暫定字幕產生草稿，每次驗證至多 8 個 ID。固定輸入平均解碼時間縮短 19.94%–20.01%，含 20 筆拒絕後重算。尚未量測草稿的原速交付。
