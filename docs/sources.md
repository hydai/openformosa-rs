# 模型來源

從專案根目錄執行各模型手冊中的 `hf download`。先在 Hugging Face 確認該模型當前條款與存取許可，需要登入時用 `hf auth login`。憑證交由本機工具管理。下載權限和再散布條件分開確認。

| 模型 | 固定版本 | 載入依據 |
|---|---|---|
| [OpenFormosa/barbet-1b-structured-sft](https://huggingface.co/OpenFormosa/barbet-1b-structured-sft/tree/75c13b17b811475afbffa7fd390b2acf19ed8f1a) | `75c13b17b811475afbffa7fd390b2acf19ed8f1a` | [清單](../references/barbet-sft.json) |
| [OpenFormosa/blackbear-asr](https://huggingface.co/OpenFormosa/blackbear-asr/tree/fb9e3fb4b2fa596eb7222d17755205b800ac83ce) | `fb9e3fb4b2fa596eb7222d17755205b800ac83ce` | [清單](../references/blackbear-asr.json) |
| [OpenFormosa/blackbear-flash-asr](https://huggingface.co/OpenFormosa/blackbear-flash-asr/tree/a5e204d67e99cf551a0036d79b6b72a770c4190b) | `a5e204d67e99cf551a0036d79b6b72a770c4190b` | [清單](../references/blackbear-flash.json) |
| [OpenFormosa/sikadeer-ocr](https://huggingface.co/OpenFormosa/sikadeer-ocr/tree/e6c04dcb17a9a38ddc8fbdcb53152b5087dc5012) | `e6c04dcb17a9a38ddc8fbdcb53152b5087dc5012` | [清單](../references/sikadeer-ocr.json) |
| [OpenFormosa/BlueMagpie-TTS](https://huggingface.co/OpenFormosa/BlueMagpie-TTS/tree/b395556e062d45131d7df27d81a62c02f3a85783) | `b395556e062d45131d7df27d81a62c02f3a85783` | [清單](../references/bluemagpie-v1.json) |
| [OpenFormosa/BlueMagpie-TTS-v2](https://huggingface.co/OpenFormosa/BlueMagpie-TTS-v2/tree/7b54570fb8b4b06a77b065fb71a3a970d1f6a8a0) | `7b54570fb8b4b06a77b065fb71a3a970d1f6a8a0` | [清單](../references/bluemagpie-v2.json) |
| [V2 專用 Barbet](https://huggingface.co/OpenFormosa/barbet-1b-structured-sft/tree/25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521) | `25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521` | [encoder_files](../references/bluemagpie-v2.json) |

上游六個模型卡均標示 Apache-2.0。V1 的語者向量、外部資料與評測集有各自的條件，見[授權索引](../THIRD_PARTY_NOTICES.md)。兩版 Barbet 不可互換。`references/` 固定的是已驗證版本，請勿用最新快照覆蓋。版本變更時在新目錄重新驗證大小、雜湊和結構，再重跑對照。
