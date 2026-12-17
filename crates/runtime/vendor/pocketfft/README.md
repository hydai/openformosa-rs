# pocketfft

`pocketfft_hdronly.h` 取自 [mreineck/pocketfft](https://github.com/mreineck/pocketfft/blob/0fa0ef591e38c2758e3184c6c23e497b9f732ffa/pocketfft_hdronly.h)，保留上游原檔，對應 [PyTorch 固定版的子模組](https://github.com/pytorch/pytorch/tree/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/third_party/pocketfft)。SHA-256 為 `b15ca29cf47025e76c966d0c5a061e9b56e3e2b312cb05e993ee696f8d9812e5`。

macOS 由 [build.rs](../../build.rs) 編譯 [spectrum.cpp](../../src/flash/spectrum.cpp)。散布二進位時，在隨附文件或材料中保留完整 [LICENSE](LICENSE)。更新前重跑 [Flash 固定與實際錄音驗證](../../../../docs/flash.md)，確認低能量頻帶和 logits 的誤差。
