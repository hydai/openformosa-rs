# openformosa-rs 上游授權與修改聲明

本專案由社群獨立移植，與 OpenFormosa 的官方發行分開維護。原創部分採 [Apache License 2.0](LICENSE)。本檔與 [NOTICE](NOTICE) 記錄來源和改動，第三方檔案保留各自的著作權及授權。散布原始碼或二進位時，請隨附適用的完整條款、署名與修改聲明。

## OpenFormosa

下列程式均以固定 Git 版本為準。移植時將 Python 模型的計算流程改寫為 Rust，另行實作 CPU、Accelerate、Metal 算子、記憶體布局、載入檢查與 CLI。原文內容相同者共用一份檔案。元件內的本地修改說明接在上游原文之後。

| 上游程式與版本 | 移植範圍 | 原文 |
|---|---|---|
| [Barbet · `576e9aefb0`](https://github.com/OpenFormosa/Barbet/tree/576e9aefb0f0571d93c839bda01c94ac8abd20a2) | 文字生成、GQA 與 Mamba2 | [Apache-2.0](licenses/Barbet/LICENSE) · 上游未附 NOTICE |
| [blackbear-asr · `504dd66659`](https://github.com/OpenFormosa/blackbear-asr/tree/504dd66659859d184ad48d6aa502c74898298830) | 聲學網路、任務提示與串流解碼 | [Apache-2.0](crates/runtime/src/blackbear/LICENSE) · [NOTICE](crates/runtime/src/blackbear/NOTICE) |
| [blackbear-flash-asr · `093daca8de`](https://github.com/OpenFormosa/blackbear-flash-asr/tree/093daca8dead58a745c62c57f6e38db6e12dd088) | 音訊前端、編碼器與 CTC | [Apache-2.0](crates/runtime/src/flash/LICENSE) · [NOTICE](crates/runtime/src/flash/NOTICE) |
| [sikadeer-ocr · `79a74331ff`](https://github.com/OpenFormosa/sikadeer-ocr/tree/79a74331ff611cd45c6935a15fe7464139fbca0d) | 影像前處理、視覺網路與座標還原 | [Apache-2.0](crates/runtime/src/sikadeer/LICENSE) · [NOTICE](crates/runtime/src/sikadeer/NOTICE) |
| [BlueMagpie-TTS · `1aef357945`](https://github.com/OpenFormosa/BlueMagpie-TTS/tree/1aef3579454af9bea0323a35f68a916684012759) | 聲學採樣、VAE 與檔案轉換 | [Apache-2.0](crates/runtime/src/bluemagpie/LICENSE) · [NOTICE](crates/runtime/src/bluemagpie/NOTICE) |
| [BlueMagpie-TTS-v2 · `458703a485`](https://github.com/OpenFormosa/BlueMagpie-TTS-v2/tree/458703a48557e323c15956ba1819e5e9877a9567) | 讀音、時序、Flow、解碼與浮水印 | [Apache-2.0](crates/runtime/src/bluemagpie_v2/LICENSE) · [NOTICE.md](crates/runtime/src/bluemagpie_v2/NOTICE.md) |

[程式授權雜湊](licenses/openformosa.json)及[模型授權雜湊](licenses/models.json)記錄上游原文的長度和 SHA-256。[模型來源](docs/sources.md)另列七份快照。BlueMagpie V1 的模型倉庫在固定版本未附單獨的聲明，請依程式庫的 NOTICE 確認範圍。

- Barbet Structured SFT 由 voidful / OpenFormosa 發行，斷詞器源自 voidful/PangolinTokenizer。兩版快照共用 [LICENSE](licenses/barbet-sft/LICENSE)、[NOTICE](licenses/barbet-sft/NOTICE) 和 [NOTICE.md](licenses/barbet-sft/NOTICE.md)。完整訓練集的[資料存取聲明](licenses/barbet-sft/LICENSE_DATA.md)另列。
- BlackBear 使用 Barbet。上游另含 [mamba-ssm 2.3.2.post1 條款](licenses/mamba_ssm_triton/LICENSE)，此處未附 Triton 核心。
- V1 使用 OpenBMB VoxCPM。見 [VoxCPM 授權](crates/runtime/src/bluemagpie/VOXCPM-LICENSE)和[上游修改記錄](crates/runtime/src/bluemagpie/VOXCPM-PROVENANCE.md)。`speaker_centroids.pt`、`hung_yi_lee_speaker_centroids.pt`、`speaker_b_embedding.pt` **及使用它們合成的語音僅限研究**。使用聲音前須取得權利人同意。公開合成內容請依 [OpenFormosa 使用政策](https://openformosa.com/acceptable-use/)標示。
- V2 [原始資產聲明](licenses/bluemagpie-v2/README.md)列出 CAM++（3D-Speaker，經 CosyVoice，Apache-2.0）、[CMUdict](licenses/cmudict/LICENSE)（BSD-2-Clause）與 Montreal Forced Aligner。MFA 臺灣國語辭典及 G2P 模型由 M. McAuliffe 等人提供，見[署名](licenses/bluemagpie-v2/mfa_mandarin/ATTRIBUTION.md)和 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。轉換器在使用者端重排特徵、詞索引與讀音規則，未附轉換資料。
- V2 文字前端參考 [MFA 3.4.3](licenses/mfa-3.4.3/LICENSE)、[Pynini 2.1.7](licenses/pynini-2.1.7/LICENSE)、[OpenFst 1.8.4](licenses/openfst-1.8.4/COPYING)、[spacy-pkuseg 1.0.2](licenses/spacy_pkuseg-1.0.2/LICENSE)、[dragonmapper 0.3.0](licenses/dragonmapper-0.3.0/LICENSE)、[hanziconv 0.3.2](licenses/hanziconv-0.3.2/LICENSE) 和 [zhon 2.1.1](licenses/zhon-2.1.1/LICENSE)。分詞、詞性和轉音素運算已在 Rust 重寫。

## 原生程式與依賴

| 來源 | 適用部分及授權 |
|---|---|
| pocketfft | Flash 的原始 C++ 標頭。[版本](crates/runtime/vendor/pocketfft/README.md) · [條款](crates/runtime/vendor/pocketfft/LICENSE) |
| PyTorch MPS | BlueMagpie 依固定版本重寫 FP32 常態取樣。[2.15 的 Metal 核心](https://github.com/pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/aten/src/ATen/native/mps/kernels/Distributions.metal)與[Philox](https://github.com/pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/c10/metal/random.h)、[2.11 的 MPSGraph](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/mps/operations/Distributions.mm)與[狀態初始化](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/mps/MPSGeneratorImpl.mm)。上游 Objective-C++ 檔案標示 Copyright © 2022 Apple Inc.。[PyTorch 授權](crates/runtime/vendor/attention/LICENSE) |
| PyTorch 和 Arm Optimized Routines | 指數近似與歸約順序。[改寫說明](crates/runtime/vendor/attention/NOTICE.md) · [PyTorch](crates/runtime/vendor/attention/LICENSE) · [Arm](licenses/arm-optimized-routines/LICENSE) |
| SLEEF | 音色和浮水印數學函式。[改寫說明](crates/runtime/vendor/voice/NOTICE.md) · [BSL-1.0](crates/runtime/vendor/voice/LICENSE) |
| AudioSeal | Meta 的浮水印生成器與模型，原生版本重寫卷積與循環層。[說明](crates/runtime/vendor/audioseal/NOTICE.md) · [MIT](crates/runtime/vendor/audioseal/LICENSE) |
| OpenCV 5.1.0 | OCR 選用的外部動態函式庫。[授權](licenses/opencv-5.1.0/LICENSE) · [著作權](licenses/opencv-5.1.0/COPYRIGHT) |
| Cargo | [全部鎖定套件與條款](licenses/CARGO.txt)，含建置和其他平台。objc2 系列另見[上游與 Apple SDK 說明](licenses/objc2/LICENSE.md)及 [MIT](licenses/objc2/MIT.txt)。 |

## 外部資料與再散布

README 的[花蓮告示](docs/demos/hualien.png)為本專案自製。[V1](docs/demos/bluemagpie-v1.wav) 與 [V2](docs/demos/bluemagpie-v2.wav) 範例均為 **AI 合成語音**。V1 使用空語者標記，未載入受限語者向量。V2 使用模型的音色先驗，保留整句 AudioSeal 浮水印。兩段均未使用真人參考錄音。轉載時請保留合成標示，詳見 [OpenFormosa 使用政策](https://openformosa.com/acceptable-use/)。

[語音測試清單](references/flash-speech.json)使用數位產業署 Taiwan Tongues 國語及臺語樣本（[CC0](https://creativecommons.org/publicdomain/zero/1.0/)）及 JacobLinCool/TaiMECS（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。[臺語測試](references/blackbear-sutian.json)與 V2 腔調資料涉及教育部[《臺灣台語常用詞辭典》](https://sutian.moe.edu.tw/)（[CC BY-ND 3.0 TW](https://creativecommons.org/licenses/by-nd/3.0/tw/)）。本機生成的腔調表留在使用者端。SikaDeer 的[印刷文字](tests/fixtures/sikadeer-print.txt)對應上游合成範例。

此處散布原始碼與測試所需的少量文字、數值和雜湊。未附模型、實際錄音、字典、Python 環境、外部函式庫或 Apple SDK。下載、重新封裝這些項目或提供服務前，應逐一檢查實際使用版本的條款。
