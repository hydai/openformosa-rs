# 2026-12-17．I11–I13 BlueMagpie 自然時長差異

## 對照與目的

[R08、R09](../requirements.md) · [S08、S09](../spec.md) · [I11–I13](../implementation.md) · [V08、V09](../validation.md) · [D108](../decisions.md)

[首頁](../../README.md)兩個 GPU 欄位省略倍率。[上輪](2026-12-17-resident-optimizations.md)指定同一個種子與文字後，V1 的 MPS 產生 24 個區塊，Rust 產生 18 個。V2 的 MPS 產生 2.58 秒，Rust 產生 2.68 秒。這次要判斷差距出現在哪個階段，能否只換該階段的輸入就重現，以及較短的音訊是否有明顯漏字。

**這一句的主要差異來自取樣裝置。** 在三種運算路徑間交換相同的隨機值，兩組長度都能雙向重現。實驗沒有固定輸出長度、調整停止門檻或修改正式程式。下方另列其他種子的例外。

## 實作與選擇

- 使用 `9c48546` 的 Rust 執行庫與[固定的上游版本](../sources.md)。Apple M5 Max、128 GiB、macOS 26.7.3，V1 的 PyTorch 為 2.15.0，V2 為 2.11.0。Python 環境依 [D101](2026-12-17-performance.md#準備上游環境) 準備。Rust GPU 兩組都以 `auto` 選到 TensorOps。CPU 執行緒設定與首頁相同。
- [診斷工具](../../tools/reference/trace_tts_lengths.py)共用[測速程式](../../tools/reference/readme_torch.py)的模型載入與驗證流程，以「早安，今天我們一起去花蓮看海。」為輸入。本文的「噪音」指模型取樣時用的 FP32 常態分布隨機值。固定模型運算裝置，分別以 CPU 和 MPS 產生這些值。每個請求重設種子，V1 的各區塊沿用同一串亂數。只交換指定形狀與種子的張量，模型其餘運算仍在原裝置。
- Rust 的 [Noise](../../crates/runtime/src/bluemagpie/noise.rs)實作 CPU 使用的 MT19937 和 Box-Muller。用[獨立副本補丁](../../tools/reference/tts_draws.patch)在 V1 轉置與 V2 乘上溫度係數 0.6 前記錄原值，另一路在同一位置重播 MPS 樣本。每次派送核對實際使用的 FP32 小端序位元組和 SHA-256。V1 自然停止後不再抽樣，只比較共同前綴。重播資料提早用盡會報錯，不能用檔案長度決定停止位置。
- 正式 Rust、PyTorch CPU、PyTorch MPS 都先以各自的自然設定重跑。另測種子 0、42。主對照共 24 次 PyTorch 和 12 次 Rust，含輸出回讀、追蹤及跨裝置搬移。另做種子 42 的單點介入和首頁的 Flow 對照。這些時間不納入首頁。原始記錄、語音、噪音、文字狀態及音色向量僅存本機 `.local/length108/`。

## 重跑與結果

### V1 在哪個區塊停止

空語者、10 步、CFG 2、自然停止上限 160。每個區塊有 7,680 個 48 kHz 樣本，長 160 ms。每次抽取形狀 `[1, 64, 4]` 的聲學噪音。表內單位為區塊，欄位是實際執行模型的裝置。

| 種子 | 噪音來源 | PyTorch CPU | PyTorch MPS | Rust Metal |
|---|---|---:|---:|---:|
| 314159 | CPU | 18 | 18 | 18 |
| 314159 | MPS | 24 | 24 | 24 |
| 0 | CPU | 19 | 19 | 19 |
| 0 | MPS | 24 | 24 | 24 |
| 42 | CPU | 17 | 16 | 16 |
| 42 | MPS | 18 | 18 | 18 |

首頁種子 314159 的 CPU 和 MPS 第一塊噪音雜湊分別以 `cd897a7`、`0350617` 開頭。Rust 正常生成的 4,608 個浮點值逐位元符合 PyTorch CPU 的 18 次抽樣。固定 MPS 運算時，兩次執行的首個條件向量 `mu` 相同，第一個聲學區塊的潛變量已經不同。第一步的停止判斷使用生成前的狀態。後續判斷會讀到前一步的聲學回饋。

[停止判斷](../../crates/runtime/src/bluemagpie/mod.rs)與上游同樣從第 4 塊開始檢查，一次達到 0.5 即停止。第 18 塊使用 CPU 噪音時，MPS 與 Rust 的停止機率分別為 0.820086、0.819691，兩邊都停在 2.88 秒。改用 MPS 噪音後，兩邊的第 18 塊都是約 0.001320，第 24 塊才達約 0.703044，得到 3.84 秒。所有自然停止對照都沒有觸發強制截斷或重試。

### V2 何時決定長度

音色先驗、8 步、CFG 2.5、單段、自然時長、保留 AudioSeal。只交換[音色先驗](../../crates/runtime/src/bluemagpie_v2/voice.rs)最初的 192 個值。後面的 [Flow](../../crates/runtime/src/bluemagpie_v2/assembly/sampling.rs) 保留各自的聲學噪音。單位為秒。

| 種子 | 音色噪音來源 | PyTorch CPU | PyTorch MPS | Rust Metal |
|---|---|---:|---:|---:|
| 17 | CPU | 2.68 | 2.68 | 2.68 |
| 17 | MPS | 2.58 | 2.58 | 2.58 |
| 0 | CPU | 2.52 | 2.52 | 2.52 |
| 0 | MPS | 3.48 | 3.48 | 3.48 |
| 42 | CPU | 2.66 | 2.64 | 2.66 |
| 42 | MPS | 2.76 | 2.78 | 2.76 |

種子 17 的兩個 MPS 請求中，32 個音素的 ID 和文字狀態一致。換噪音後音色向量改變，帶入[時長預測](../../crates/runtime/src/bluemagpie_v2/timing.rs)的條件也改變。這個快照使用 TimingModel7，時長模型本身沒有另外抽樣。[規劃器](../../crates/runtime/src/bluemagpie_v2/plan.rs)將句尾停頓至少留到 300 ms。最後將時間格補成偶數，每兩格合成一幀。以下按 Rust 實際計畫拆解，每格 10 ms。

| 音色噪音 | 音素合計 | 句首 | 句尾預測 → 保留 | 補齊 | 合計 | 聲學幀 | 16 kHz 樣本 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 212 | 25 | 10 → 30 | 1 | 268 | 134 | 42,880 |
| MPS | 200 | 28 | 18 → 30 | 0 | 258 | 129 | 41,280 |

相差 120 ms 的音素、反向相差 30 ms 的句首，加上 10 ms 補齊，合計 100 ms。兩者都在聲學取樣、波形解碼與加印之前決定幀數。

### 種子 42 的取整邊界

即使輸入噪音逐位元相同，光是上游 CPU 和 MPS 的計算也會出現例外。

- V1 使用 CPU 噪音。第 7 次聲學回饋第一次出現不同的[純量量化](../../crates/runtime/src/bluemagpie/acoustic.rs)結果。通道索引 118 的 `tanh(x) × 9` 在 CPU 是 0.499667，MPS 是 0.500004，分別量化成 0 與 1/9。只把 MPS 的這一格換回 CPU 值，繼續自由生成，停止點從 16 變成 17。這次介入可以改變停止點，沒有證明後面所有機率都相同。
- V2 使用 CPU 音色噪音。第 16 個音素在 CPU、MPS 預測為 3.50313、3.49802 格，取整後分別為 4、3。使用 MPS 音色噪音時，差異換到第 29 個音素，預測為 6.49425、6.50825 格。兩組各只差一格，補齊後各差 20 ms。在 MPS 時長模型只換入 CPU 文字狀態，兩組的整數音素時長都與 CPU 一致。只換入 CPU 音色向量則仍各有一處差異。
- 這些介入定位了會改變決策的邊界。上游的裝置差異不足以指認文字編碼中某一個算子，也不能保證不同版本的 GPU、框架或其他句子會走同一條路。

### 回讀與限制

以完整版 [BlackBear-ASR](../blackbear.md) 讀回首頁種子的 12 份主對照音訊。每個模型各有上游 CPU、MPS 與 Rust Metal 三種運算設定，各用兩組噪音。V1 以 FFmpeg 重取樣為 16 kHz，V2 保留加印。Rust 正式路徑的兩個 WAV 與[已公開示範](2026-12-17-demos.md)完全相同。

- V1 的六份逐字稿都符合原句，包含自然停止在 18 和 24 個區塊的版本。這項檢查看不出短版有漏字或截尾。不能據此認定兩段音訊的節奏與品質相同，也不適用於強制上限 18 個區塊的測速組。
- V2 的上游原生 CPU、原生 MPS 與 Rust 原生設定都得到原句。上游 CPU 和 Rust 只改用 MPS 音色噪音時，讀回的句子中「今天」成了「今年」。上游 MPS 只換成 CPU 音色噪音仍得到原句。
- 加測四次上游 V2。維持兩種音色輸入，僅把聲學 Flow 的噪音換到另一個裝置產生。下表每格在上游 CPU 和 MPS 各跑一次，合併了前述四次上游主對照及這四次追加測試。

| 音色噪音 | Flow 噪音 | 長度 | CPU 與 MPS 音訊的辨識結果 |
|---|---|---:|---|
| CPU | CPU | 2.68 秒 | 均為「今天」 |
| CPU | MPS | 2.68 秒 | 均為「今天」 |
| MPS | CPU | 2.58 秒 | 均為「今年」 |
| MPS | MPS | 2.58 秒 | 均為「今天」 |

在這次測試中，換 Flow 噪音可以改變逐字稿，幀數和長度則維持原值。這項測試只用一款辨識器和一個句子。沒有人工聽辨，無法斷定差異來自實際讀音或辨識錯誤。

### 重跑命令

從儲存庫根目錄使用 `0d802d9` 的診斷工具。先備妥 [V1](../bluemagpie.md)、[V2](../bluemagpie-v2.md) 及 [BlackBear](../blackbear.md) 的本機權重、上游與 Python 環境。下列指令在同一個 shell 執行。測試副本只放在新建的 `.local` 子目錄，補丁不套用至正式工作區。

```sh
set -eu
out=$(mktemp -d .local/lengths.XXXXXXXX)
mkdir "$out/src"
git archive 9c48546 Cargo.toml Cargo.lock rust-toolchain.toml crates references tests | tar -x -C "$out/src"
git apply --check --directory="$out/src" tools/reference/tts_draws.patch
git apply --directory="$out/src" tools/reference/tts_draws.patch
(
  export CARGO_TARGET_DIR="$PWD/$out/target" CARGO_BUILD_BUILD_DIR="$PWD/$out/build"
  cargo build --release --locked --offline --manifest-path "$out/src/Cargo.toml" \
    -p openformosa-rs --bin openformosa-rs
)
for model in v1 v2; do
  python3 -B tools/reference/trace_tts_lengths.py "$model" \
    --binary "$out/target/release/openformosa-rs" --out "$out/report-$model" \
    > "$out/$model-summary.jsonl"
done
cmp "$out/report-v1/v1-314159-rust-native.wav" docs/demos/bluemagpie-v1.wav
cmp "$out/report-v2/v2-17-rust-native.wav" docs/demos/bluemagpie-v2.wav
```

每個摘要各六列。`draws` 是噪音來源，`cpu`、`mps`、`rust` 是樣本數。`boundary` 記錄種子 42 的取整對照。檔名依模型、種子、運算裝置、噪音來源排列，`rust-native` 代表 Rust 內建亂數。`.raw` 記錄實際送入的浮點樣本，`.json` 為每次生成結果，`.log` 為診斷副本的逐次抽樣和 V2 計畫。若新版自然停止得比可用重播資料晚，診斷應報錯，不能截斷或以零補足。

以下是可選的聲學噪音對照。保留音色噪音原始檔逐位元比對。`swap-運算裝置-音色來源` 的 Flow 亂數由另一裝置產生。

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
for device in mps cpu; do
  .local/magpie-env/bin/python -B - "$out/report-v2" "$device" <<'PY'
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, "tools/reference")
import torch, readme_torch
from trace_tts_lengths import Probe, write_audio
out, device = Path(sys.argv[1]), sys.argv[2]
source = "cpu" if device == "mps" else "mps"
torch.set_num_threads(4)
torch.manual_seed(0)
with torch.no_grad():
    p = Probe()
    run = readme_torch.v2(device, observer=p)
    original = torch.randn
    for voice in ("cpu", "mps"):
        trace = []
        def flow(*args, **kw):
            x = original(*args, **kw)
            if x.ndim == 3 and x.shape[-1] == 32 and kw.get("generator") is not None:
                assert kw["generator"].initial_seed() == 17
                gen = torch.Generator(device=source).manual_seed(17)
                x = original(*args, **dict(kw, device=source, generator=gen)).to(device)
                trace.append(x.shape[1])
            return x
        with patch.object(torch, "randn", flow):
            row, noise, audio = p.capture(run, "v2", device, voice, 17)
        stem = out / f"v2-17-{device}-{voice}"
        assert trace == [len(audio)//320] and noise == stem.with_suffix(".raw").read_bytes()
        print(device, voice, source, trace, row["ticks"])
        write_audio(out / f"swap-{device}-{voice}.wav", audio, 16000)
PY
done
```

回讀需要 FFmpeg 和另外建置的正式 CLI。重跑時只處理原始 WAV，另存重取樣結果。

```sh
cargo build --release --offline --locked -p openformosa-rs --bin openformosa-rs
mkdir "$out/16k"
for wav in "$out"/report-v1/*.wav "$out"/report-v2/*.wav; do
  input="$wav"
  case "$wav" in
    */report-v1/*)
      input="$out/16k/${wav##*/}"
      ffmpeg -loglevel error -n -i "$wav" -ac 1 -ar 16000 -c:a pcm_s16le "$input"
      ;;
  esac
  target/release/openformosa-rs blackbear --model .local/blackbear-full-fb9e3fb \
    --input "$input" --language zh --device metal --stream > "$wav.jsonl"
  tail -1 "$wav.jsonl"
done
```

### 回歸檢查

以一般測速模式在改動前後各重跑一次，兩組都保留原本的生成量與倍率省略條件。短跑只核對行為。另從乾淨副本套用補丁，以同一批噪音重跑 12 次 Rust 合成，12 份 WAV 逐位元一致。Python 37 項測試通過，涵蓋門檻、共同前綴、抽樣次序與量化通道。

```sh
cargo build --release --offline --locked -p openformosa-rs --features ocr --example readme_bench
python3 -B tools/reference/compare_demos.py --models v1 v2 --backends gpu \
  --tts-auto --warmup 1 --rounds 2
python3 -B tools/reference/compare_demos.py --models v1 v2 --backends cpu \
  --warmup 1 --rounds 2
python3 -B -m unittest discover -s tools
python3 -B tools/check_plan.py
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
```

## 留給下一位

1. 本輪已解釋首頁兩組差異。保留 CPU 相容的亂數、原始示範和自然時長的「—」。只有同樣生成量的常駐測試才標示倍率。不要把注入資料、強制時長或另外一次的單邊測速當作原版自然生成。
2. 擴展到不同標點、語言、長句和更多種子。先核對共同抽樣前綴，再比對首次量化分歧或時長取整。若需實作與特定 PyTorch MPS 版本相容的亂數模式，應獨立驗收，並保留既有 CPU 路徑。
3. 以獨立聽辨與逐字稿分開檢查自然度、漏字、停頓及尾音。針對「今天」與「今年」保留音色和聲學取樣資訊，一次只更換一種輸入。
