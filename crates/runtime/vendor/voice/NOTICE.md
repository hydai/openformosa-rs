# V2 音色取樣的數值實作

2026-12-13。`src/bluemagpie_v2/voice_ops.rs` 和 `voice.metal` 在 Rust 與 Metal 以 FP32 重寫下列運算。沒有新增動態函式庫相依性。

- SiLU 使用的指數多項式係數與求值順序參考 [SLEEF 的單精度指數函式](https://github.com/shibatch/sleef/blob/master/src/libm/sleefsimdsp.c)。Copyright Naoki Shibata and contributors 2010 - 2024. Distributed under the Boost Software License, Version 1.0. 見 [LICENSE](LICENSE)。本機 PyTorch 2.11.0 隨附的 `torch/include/sleef.h` 標示版本 3.8.0，SHA-256 為 `32155c2c25b7b59bb25b46a667d31eabfd31f06870bce7203630b29a6873e8e0`。與同一套件的 CPU 指數輸出交叉比對。
- LayerNorm 採用 Welford 演算法。每欄更新與區塊合併次序參考本機 PyTorch 2.11.0 的 `torch/include/ATen/native/cpu/moments_utils.h`，SHA-256 為 `0225459908f720e74b4d6814e4b61734042b3d7db22fc8c9d98a889ed1126dff`。[PyTorch 授權與聲明](../attention/LICENSE)隨附。
- 單列矩陣乘法的加總次序經本機 Accelerate 及隨機輸入實測。這些數值行為須在更換硬體或套件後重驗。
