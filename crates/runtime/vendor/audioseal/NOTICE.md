# BlueMagpie V2 浮水印來源

[原生實作](../../src/bluemagpie_v2/seal.rs)依固定版 BlueMagpie V2 的 `renderer-v5/watermark.py`、本機 AudioSeal 0.2.1 的 `models.py`、`libs/moshi/modules/conv.py` 和 `lstm.py` 及實測張量重建離線生成器。權重來源與偵測器版本見[轉檔清單](../../../../references/bluemagpie-v2-seal.json)。[MIT 授權](LICENSE)來自合成模型的 `watermark/LICENSE`，Copyright (c) Meta Platforms, Inc. and affiliates. 此目錄沒有附帶模型權重。

[單精度啟動函式](../../src/bluemagpie_v2/seal_math.rs)依 SLEEF 的 `expk2f`、`xexpm1f`、`xtanhf` 與雙浮點運算改寫，另共用 [SiLU 中的指數](../voice/NOTICE.md)。參考檔案為 [sleefsimdsp.c](https://github.com/shibatch/sleef/blob/master/src/libm/sleefsimdsp.c)（Git blob `89dc3f1959915f8767f0229d283555e690acde0b`）、[df.h](https://github.com/shibatch/sleef/blob/master/src/common/df.h)（`68aa3973621cdd8e6456d0192550b2dcc1d386bc`）和 [misc.h](https://github.com/shibatch/sleef/blob/master/src/common/misc.h)（`8d972e24164c852d3270239b5852dc489edf0a3e`）。

Copyright Naoki Shibata and contributors 2010 - 2025. Distributed under the Boost Software License, Version 1.0. 見[完整授權](../voice/LICENSE)。
