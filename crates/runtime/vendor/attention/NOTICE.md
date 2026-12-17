# BlueMagpie V2 文字注意力的指數近似

2026-12-13。`src/ops/cpu.rs` 和 `src/ops/mixed.metal` 的 `attention_exp` 以 Rust 與 Metal 重寫，用於重現固定模型完整四鍵群組的數值。近似係數和求值次序來自 PyTorch 2.11.0 的 `torch/include/ATen/cpu/vec/vec128/vec128_float_neon.h` 中的 `vexpq_f32_u20`，該標頭註明源自 [Arm Optimized Routines 的 expf](https://github.com/ARM-software/optimized-routines/blob/master/math/aarch64/advsimd/expf.c)。本機標頭 SHA-256 為 `9ed4d48d4a84e601b903609dc79fdcddf0487e3a3387e0e2984883262e2071ec`。

參見一併保留的 [PyTorch 授權與著作權聲明](LICENSE)，摘自相同版本套件的 `dist-info/licenses/LICENSE` 開頭 PyTorch 本體段落。未連結 PyTorch 至 Rust 執行檔。尾端不足四鍵時，CPU 使用系統指數函式，Metal 另以八階 Taylor 展開求值。
