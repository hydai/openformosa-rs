# 2026-12-17．I14 原始碼發行準備

## 對照與目的

R01、R02、R08、R09、R10，S01、S02、S08–S10，I11、I12、I14，V01、V02、V08–V10，[D98](../decisions.md)。目標是能從未配置模型的目錄建置、檢查授權及執行離線測試。效能與品質基準見[先前紀錄](milestones.md)。

## 實作與選擇

- CLI、Cargo 套件和 Rust 匯入名稱統一使用 `openformosa-rs` 前綴，Rust 識別字以底線表示。沿用既有 `openformosa_pku_*_v1`、`openformosa_g2p_*_v1` 和測試環境變數，避免破壞呼叫端。上游名稱、模型 ID 和檔案格式保持原樣。
- 固定上游授權及資料限制。六個 Git 版本共 14 份原文，六個主要模型快照共 13 份，另核對 V2 的專用 Barbet 四份。相同內容共用檔案。對照 [Cargo.lock](../../Cargo.lock) 中的 138 個外部套件，130 個從套件檔取得原文，六個 objc2 家族套件與兩版 r-efi 依授權選項補列。見[完整索引](../../THIRD_PARTY_NOTICES.md)。
- 將歷次試驗整理成里程碑及決策索引。測試仍使用的 14 個對照檔移至 `tests/fixtures/bluemagpie/`，與原始記錄逐位元組相同。原始追蹤與過渡期 Python 工作程序不再是編譯或測試依賴。
- V2 轉檔器去除對舊版混合推論工具的引用，改由固定版前端取得詞庫及標籤。首次重跑發現 PKU 仍引用已移除的名稱，移除多餘欄位後重新核對所有輸出。BlackBear 直接讀取 Flash 本機產生的三筆音訊摘要。
- [.gitignore](../../.gitignore) 保護本機資產。[發行工具](../../tools/check_release.py)另外檢查逐檔清單、可疑憑證、絕對路徑、二進位、符號連結及聲明雜湊，只封裝通過檢查的內容。

## 重跑與結果

在 Apple Silicon M5 Max，Rust 1.100.1、OpenCV 5.1.0 上，先執行[交接流程](../handoff.md)，從解壓後的專案根目錄執行下列命令。一般測試不需模型。

```sh
cargo test --offline --release --locked --workspace --all-targets --all-features
cargo test --offline --release --locked --workspace --doc
cargo build --release --offline --locked -p openformosa-rs --features ocr
target/release/openformosa-rs --version
```

| 案例 | 預期 | 實際 | 判定 |
|---|---|---|---|
| V01 | 空白工作區建置並執行測試 | 預設 231 通過、40 略過。全功能 239 通過、48 略過。兩組均無失敗 | 通過 |
| V01、V02 | 指定外部資產執行 CLI | 另啟用 `offline_cli`、`flash_wave` 均通過。兩個 ASR 有 final 事件，OCR 回傳整頁結果 | 抽測通過 |
| V08 | 保持轉換結果 | V1 一般權重及 V2 十五組轉換資料均與原版相同 | 通過 |
| V08、V09 | 語音格式與固定案例一致 | V1 48 kHz，V2 16 kHz。下列 V2 WAV 與 D83 相同 | 抽測通過 |
| V10 | 驗證來源與發行邊界 | 12 項 Python 測試通過，涵蓋非清單檔案、符號連結、憑證樣本、忽略規則失效、聲明變動及封裝重現 | 通過 |

額外 CLI 測試可設定 `BARBET_MODEL`、`FLASH_TEST_DIR`，分別指向 [Barbet 快照](../native.md)與 [Flash 合成資料](../flash.md)，再執行 `cargo test --offline --release --locked -p openformosa-rs --features ocr --test offline -- --ignored`。ASR 使用 [Flash 語料](../../references/flash-speech.json)的 `zh-00.wav`，OCR 使用上游 `synthetic_printed_page.jpg`。V1 和 V2 按手冊在新目錄轉出，使用 `cmp` 和 `diff -qr` 比對權重與各輸出目錄。原始快照和本機資料皆不隨包提供。

固定 V2 範例需[轉換好的資產](../bluemagpie-v2.md)及相容 Metal 4 硬體。兩份 WAV 皆為 29,760 個樣本，完整檔案的 SHA-256 為 `247d9a0da549441b4d9b1e1219bfd014e5f0dde1e527bec9b2ce8d7d05f75fb1`。

```sh
target/release/openformosa-rs tts-v2 --assets .local --device tensor \
  --flow-tile 16x32 --overlap-voice --text '早安，臺灣。' \
  --seed 17 --steps 8 --cfg 2.5 --output .local/check-v2.wav
shasum -a 256 .local/check-v2.wav
```

## GitHub 公開方式

[hydai/openformosa-rs](https://github.com/hydai/openformosa-rs) 使用 `main` 分支。原工作區沒有 Git 歷史，首次公開的單筆提交 `6f522ba` 僅收錄[發行清單](../../tools/release-files.txt)中的 296 個檔案。提交前核對暫存檔名和內容，並依[交接流程](../handoff.md)從公開倉庫重驗。模型、開發備份及本機驗證產物均留在倉庫外。

後續依 [D99 的重建方式](2026-12-17-history.md)補入開發過程。首次公開的程式碼與發行工具保留在 D98，檔案清單另納入歷史文件。

## 留給下一位

本輪使用已取得的模型與轉換環境。未重新安裝所有上游環境、重跑全部品質與效能基準，亦未驗收其他晶片。模型、錄音及特定硬體測試仍需滿足個別前置條件。I14 待完成 API 與二進位發行驗證。換版時請先依[來源清單](../sources.md)核對授權及快照，再依 V10 重新建置。
