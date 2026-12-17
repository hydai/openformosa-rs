# Notices

BlueMagpie-TTS V2. Code, documentation and weights: Apache License 2.0 (`LICENSE`).
The weights and the frozen text encoder are downloaded separately (`scripts/download_assets.py`).

| Component | Where | Use | License |
|---|---|---|---|
| Barbet 1B structured SFT (`OpenFormosa/barbet-1b-structured-sft`) | downloaded by `scripts/download_assets.py` | frozen text encoder | Apache-2.0 |
| CAM++ speaker verification model (3D-Speaker project): the ONNX file distributed with FunAudioLLM/CosyVoice, unchanged (sha256 `a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73`) | weights `third_party/campplus.onnx` | speaker embedding input; also scores voice similarity in `eval/` | Apache-2.0 |
| CMU Pronouncing Dictionary | weights `third_party/cmudict.dict` | English lexicon | BSD-2-Clause |
| Montreal Forced Aligner Mandarin dictionary `mandarin_taiwan_mfa` and G2P model | weights `third_party/mfa_mandarin/` | Mandarin readings of words | CC BY 4.0 (see its `ATTRIBUTION.md`) |
| Montreal Forced Aligner 3.4.3: `PhonetisaurusRewriter`, `ChineseTokenizer` (copied) | `renderer-v5/mfa_lite/` | text front end without Kaldi | MIT |
| Pynini (with OpenFst), spacy-pkuseg, dragonmapper, hanziconv | main environment (`requirements.txt`) | text front end | their own licenses |
| Montreal Forced Aligner, Kaldi | fine-tuning environment (`environment-frontend.yml`) | forced alignment for fine-tuning | their own licenses |
| 教育部《臺灣台語常用詞辭典》(Ministry of Education, Taiwan), open-data file `kautian.ods`, edition of 2026-12-06, unchanged | weights `tables/kautian.ods` | place accents for Taiwanese: `scripts/install_assets.py` builds `nan/models/accent_regions.json` from it on the user's machine; that table is not distributed | CC BY-ND 3.0 TW, <https://sutian.moe.edu.tw> |
| AudioSeal (Meta) | weights `watermark/generator.pth`, package `audioseal` | watermark on every output (to have a clip checked, e-mail it to hello@openformosa.com) | MIT (code and weights) |
| PyTorch, Transformers, ONNX Runtime and the other packages of `requirements.txt` | main environment | runtime | their own licenses |

Which 3D-Speaker checkpoint the CAM++ ONNX file was exported from is not stated upstream.

Part of the readings and words in `tables/han2tl.json`, `tables/tl_words.json` and `tables/tailo_syllables.json` come
from 教育部《臺灣台語常用詞辭典》.

Every other weight file was trained from scratch by the OpenFormosa community.

## 本專案的修改

2026-12-13。上述清單來自 OpenFormosa/BlueMagpie-TTS-v2，版本
`458703a48557e323c15956ba1819e5e9877a9567`，上游條款見 [LICENSE](LICENSE)。
本專案依 `renderer-v5/fast_flow.py` 與 `decoder/model.py` 的計算流程重新實作 Rust、
Accelerate 及 Metal 版本，改變矩陣排列、分支批次的記憶體配置、GELU 計算與逆頻譜轉換。
上游的引擎、音色模型、語言資料與 AudioSeal 權重須另行準備。此處沒有附帶權重或音檔。

同日加入的 `plan.rs`、`score.rs` 和共用 Metal 算子依上述同一版本的
`renderer-v5/control.py`、`prosody.py`、`gen_v5.py`、`renderer-v6/model_v6.py`
與 `src/barbet_speech/models/` 的音素、時序和文字投影層改寫。改用有界整數分配、
合併有效遮罩及 CPU 與 Metal 共用的張量排列。

同日依同一版本 `renderer-v6/timing_v7.py`、`renderer-v5/timing.py` 及
`renderer-v5/engine.py` 的 `lock_tempo`，以 Rust 和 Metal 實作 `timing.rs`
及雙向注意力算子。限先驗音色與全域語速 1，另提供本機 EMA 權重轉換工具。
專案內只記錄權重版本、轉換設定與摘要。

2026-12-13。另依 V2 固定的 OpenFormosa/barbet-1b-structured-sft
`25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521`，在既有 Barbet 圖上實作可選的混合精度
CPU 和 Metal 文字編碼與逐層比對。模型和斷詞器仍須在本機另行取得。

2026-12-13。依相同固定版的 renderer-v5/voice_prior.py 與 engine.py，加入無描述音色先驗、
32 步固定條件轉換與 Rust CPU 和 Metal 取樣。原始權重和轉檔都留在本機。
數值運算另見 [SLEEF 與 PyTorch 聲明](../../vendor/voice/NOTICE.md)。

2026-12-13 至 2026-12-17。依固定版 `renderer-v5/engine.py`、
`renderer-v5/control.py`、`reading/num_reader.py`、`reading/num_pairs.py`
的整句時間窗、詞界、標記與數字判讀流程，在 Rust `layout.rs`、`split.rs`、
`markup.rs`、`plain.rs` 和 `rules.rs` 重新實作。採用 Unicode 碼位座標、
標點群及區間覆蓋表切段。原生版本在同一程序完成規劃和波形輸出。
PKU 分詞、詞性、國語轉音素和讀音查詢的來源見[第三方授權](../../../../THIRD_PARTY_NOTICES.md)。

2026-12-13。依同一固定版 `reading/num_reader.py` 中的 Head 與 NumberReader，
在 Rust `head.rs` 實作語境特徵、整數讀法分類與逐位改寫。另實作有容量限制的讀法及文字狀態快取。
`tools/reference/convert_magpie_head.py` 在本機轉換另行取得的 `number_reading_head.pt`。
此專案僅附轉檔校驗資料，不含權重。

2026-12-13。依固定版 `renderer-v5/engine.py` 和 `renderer-v6/` 下的 `english.py`、
`english_stress.py`、`english_g2p.py` 與 `g2p.py`，在 Rust `english.rs`、`g2p.rs`
改寫英文讀音、重音、複合詞切分和字母轉音素推論，改用批次搜尋與快取。
`tools/reference/convert_magpie_english.py` 在本機轉換已取得的 CMU Pronouncing
Dictionary、發音表與模型。上游 NOTICE 將 CMUdict 標示為 BSD-2-Clause。
此處未附詞典、發音表、轉檔資料或權重。

2026-12-13。依同一固定版 `renderer-v5/engine.py`、`prosody.py`、`timing.py`
及 `renderer-v6/frontend_cs.py`，於 Rust `binding.rs` 和 `binding/session.rs`
重寫先驗音色的逐詞發音選擇、音節切分、文字與音素對應、時間及停頓的狀態選取。
`tools/reference/convert_magpie_binding.py` 在本機由已授權的模型產生對照表。
此處只保留表格的長度與雜湊，未附表格、逐詞轉寫資料或錄音。
