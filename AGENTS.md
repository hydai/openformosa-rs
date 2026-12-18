# openformosa-rs

CLI 和原生 MCP 共用 Rust runtime。保留 Apple Silicon Mac 的離線推論能力，勿引入 Python 或 PyTorch 作為推論依賴。轉檔、上游對照與驗證可使用 Python。

## 開發與交接

- 接續開發前先讀[交接摘要](docs/handoff.md)和[實作表](docs/implementation.md)。沿用 R / S / I / V 編號追蹤需求、規格、實作與驗收，保留設計決策的原因。
- 實作或實驗後依[範本](docs/records/template.md)記錄改動、重跑命令、結果、限制與下一步，更新工作狀態及交接摘要。
- 技術文件用繁體中文。修改首頁時同步更新 [README.md](README.md) 與 [README.en.md](README.en.md)，兩版都不使用 emoji。

## 按變更範圍驗證

從專案根目錄執行。使用 Git、Python 3.11 以上與 [Rust 指定工具鏈](rust-toolchain.toml)。首次用 `cargo fetch --locked` 取得依賴後，基本測試可離線執行，無需模型權重。

- 文件改動執行 `python3 -B tools/check_plan.py`。雙語首頁另跑 `python3 -B -m unittest tools.test_readme`，工具改動跑 `python3 -B -m unittest discover -s tools`。
- Rust 改動執行 `cargo fmt --all -- --check`，再測受影響的套件。MCP 不在 Cargo 的 `default-members` 中，單獨測試用 `cargo test --release --locked --offline -p openformosa-mcp`。
- 修改共用 runtime、跨套件行為或準備發行時，執行 `cargo test --release --locked --offline --workspace --all-targets`。
- OCR 需要 OpenCV 5 與 pkg-config。相關套件加 `--features ocr`，完整工作區另跑 `--all-features`。依模型手冊選跑需權重或裝置的 `--ignored` 測試，註明未驗證範圍。

## 效能實驗

先核對輸出，再以相同模型版本、輸入、生成參數和工作量比較。記錄實際後端及回退情形，分開量測冷啟動與常駐推論。重跑方式見[效能報告](docs/benchmarks.md)。[共用 MCP 測速腳本](tools/bench_shared.py)須能使用 Metal。

## 安全與提交

- 模型權重、轉檔產物、憑證、私人錄音、本機 MCP 設定和原始實驗資料留在 `.local/` 等忽略目錄。公開檔案增刪或改名時，逐檔審核並依路徑排序更新[發行清單](tools/release-files.txt)。
- [MCP](docs/mcp.md) 限本機 stdio 或同帳號的 Unix socket，不開網路埠、不下載權重。媒體輸入僅接受指定目錄第一層的非隱藏普通檔案，拒絕路徑與符號連結。
- 變更 Cargo 依賴後執行 `cargo fetch --locked` 和 `python3 -B tools/cargo_notices.py`，檢閱產生的 [Cargo 授權清單](licenses/CARGO.txt) 差異。
- 採用 Conventional Commits。提交前檢閱暫存差異，核對授權、工作區和實際 Git 索引。發行腳本會另建空白索引，單靠它看不到強制加入的忽略檔。

```sh
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
git diff --cached --check
git ls-files | LC_ALL=C sort | diff -u tools/release-files.txt -
```
