# openformosa-rs 交接

接續開發前先讀 [交接摘要](docs/handoff.md) 和[實作表](docs/implementation.md)。使用者希望每一階段都能從需求追到規格、實作與驗證結果。

變更需求或設計時沿用現有 R / S / I / V 編號，保留決策原因。實作或實驗後，依[範本](docs/records/template.md)記下實際改動、重跑命令、結果、限制與下一步，再更新工作狀態及交接摘要。文件以繁體中文撰寫。執行 `python3 -B tools/check_plan.py` 檢查對照與連結。新增公開檔案時逐一審核 [發行清單](tools/release-files.txt)，再用 `python3 -B tools/check_release.py` 驗證。
