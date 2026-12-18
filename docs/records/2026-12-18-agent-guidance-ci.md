# 2026-12-18．I14 開發指引和持續整合

## 對照與目的

[R10](../requirements.md) · [S10](../spec.md#s10-可接手性) · [I14](../implementation.md) · [V10](../validation.md#v10-交接演練) · [D113](../decisions.md)

以 `6262efb` 為起點。既有指引說明交接與發行流程，但接手者仍可能直接執行 `cargo test` 而漏測 MCP，或將共用推論實驗的 Metal 前提套用到 CPU 測試。這次把操作條件寫進指引，並讓無模型權重的驗證在 GitHub Actions 重跑。

## 實作與選擇

- `202284a` 更新根目錄的 [AGENTS.md](../../AGENTS.md)。依 [AAIF 撰寫建議](https://aaif.io/blog/writing-an-effective-agents-md)，按變更類型提供命令。只維護一份指引，細節連到[交接](../handoff.md)、[效能報告](../benchmarks.md)與 [MCP 手冊](../mcp.md)。
- `491410f` 新增 [Repository checks](../../.github/workflows/checks.yml)。在 Ubuntu 上核對 Git 索引、文件連結與追蹤表、發行內容、上游聲明、雙語首頁及工具測試、Rust 格式、鎖定的 Cargo 套件授權。
- 同一提交新增 [macOS tests](../../.github/workflows/macos.yml)。`--workspace` 納入 [default-members](../../Cargo.toml) 之外的 MCP。先測預設功能，安裝 OpenCV 5 和 pkg-config 後再測完整功能。只改 Markdown 或 `tools/release-files.txt` 時略過這個流程。
- PR、推送至 `main` 和手動執行均可觸發驗證。兩份流程只要求讀取倉庫，固定 [actions/checkout v7.0.1 的提交](https://github.com/actions/checkout/commit/3d3c42e5aac5ba805825da76410c181273ba90b1)，不保留 checkout 憑證。建置前可下載依賴，Rust 測試階段使用 `--offline`。整個流程不下載模型。
- 逐一審核兩個 YAML 和本紀錄，依路徑排序加入[發行清單](../../tools/release-files.txt)。若需撤回 CI，移除相應流程和清單項目，現有本機驗證命令仍可使用。

## 重跑與結果

本機為 Apple Silicon Mac、Rust 1.100.1、Python 3.15.3、OpenCV 5.1.0、actionlint 1.7.12。從根目錄執行。新環境先用 `cargo fetch --locked` 填入快取，若缺 rustfmt 先執行 `rustup component add rustfmt`。本機已有鎖定依賴，未使用私人輸入或模型。圖像與音訊示範的 SHA-256 由[發行檢查](../../tools/check_release.py)核對。

為確認測試沒有依賴開發目錄的權重，另依 [356 個公開檔案](../../tools/release-files.txt)複製一份臨時工作區，在其中重跑發行檢查和兩條 `--workspace` 命令，另加 `--target-dir target`。兩次結果與原工作區一致，副本執行前後都沒有 `.local` 模型目錄。這項檢查允許共用 Cargo 套件與編譯快取。

```sh
actionlint .github/workflows/checks.yml .github/workflows/macos.yml
cargo fetch --locked --offline
cargo fmt --all -- --check
cargo test --release --locked --offline -p openformosa-mcp
cargo test --release --locked --offline --workspace --all-targets
pkg-config --modversion opencv5
cargo test --release --locked --offline --workspace --all-targets --all-features
python3 -B tools/check_plan.py
python3 -B -m unittest tools.test_readme
python3 -B -m unittest discover -s tools
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
git diff --cached --check
git ls-files | LC_ALL=C sort | diff -u tools/release-files.txt -
```

| 案例 | 預期 | 實際 | 判定 | 證據 |
|---|---|---|---|---|
| V10 追蹤與發行 | 交接文件、清單及授權一致 | 43 份文件、41 項 Python 測試、178 個 Cargo 套件、356 個公開檔案及 38 個排除案例 | 通過 | 上方 Python 與 Git 命令 |
| V10 本機 Rust | 預設與完整功能均納入 MCP | 單測 MCP 有 6 項通過、2 項略過。工作區預設 249 通過、49 略過，完整功能 259 通過、58 略過 | 通過 | 上方 Cargo 命令 |
| V10 索引 | 即使檔案符合忽略規則，強制加入後仍能判定失敗 | 乾淨索引成功，加入合成檔後工作區檢查成功、索引比對回傳 1 | 通過 | 下方負向測試 |
| V10 流程與倉庫檢查 | YAML 語法及遠端各檢查通過 | actionlint 成功。`491410f` 尚未加入本紀錄，遠端核對 42 份文件、355 個公開檔案、41 項 Python 測試、178 個套件授權。verify 各步驟成功 | 通過 | [Repository checks](https://github.com/hydai/openformosa-rs/actions/runs/50299458936) |
| V10 遠端 macOS | 兩組測試均應與本機結果一致 | `491410f` 在 `macos-26` 預設功能 249 通過、49 略過。安裝 OpenCV 5.1.0 後完整功能 259 通過、58 略過 | 通過 | [macOS tests](https://github.com/hydai/openformosa-rs/actions/runs/50299458773/job/155149496355) |
| V10 文件分流 | 只有 Markdown 和清單變動時，仍核對公開檔案並略過 macOS 編譯 | `53af67c` 的 push 只觸發 Repository checks，43 份文件、356 個檔案、41 項 Python 測試及 178 個套件授權均通過 | 通過 | [Repository checks](https://github.com/hydai/openformosa-rs/actions/runs/50301613396) |

### Git 索引負向測試

[發行腳本](../../tools/check_release.py)使用空白 Git 索引，以便檢查尚未提交的工作區和沒有 Git 歷史的原始碼。這個測試建立獨立暫存倉庫，確認實際索引比對能補上被強制追蹤的忽略檔。最初的測試把差異方向看反，改為檢查實際索引多出的 `+.local/ci-probe.txt`，流程中的比對命令不變。

```sh
python3 -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil, subprocess

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    for name in Path("tools/release-files.txt").read_text().splitlines():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, root / name)

    def run(*args):
        subprocess.run(args, cwd=root, check=True)

    run("git", "init", "-q")
    run("git", "add", ".")
    check = ["bash", "-eo", "pipefail", "-c",
             "git ls-files | LC_ALL=C sort | diff -u tools/release-files.txt -"]
    run(*check)
    (root / ".local").mkdir()
    (root / ".local/ci-probe.txt").write_text("synthetic\n")
    run("git", "check-ignore", "-q", ".local/ci-probe.txt")
    run("git", "add", "-f", ".local/ci-probe.txt")
    run("python3", "-B", "tools/check_release.py")
    diff = subprocess.run(check, cwd=root, capture_output=True, text=True)
    assert diff.returncode == 1 and "+.local/ci-probe.txt" in diff.stdout
    print("Ignored file detected in Git index")
PY
```

## 留給下一位

本次驗證本機重跑和 GitHub 的 push 事件。PR 與手動觸發的路徑尚未分別實測。工作區檢查不會掃描 Git 歷史，仍需人工檢閱來源和個資。這次沒有量測指引對其他 Agent 的工作效率，也沒有驗證 GPU、ANE、模型輸出或效能。I14 的介面穩定化仍待完成。下次調整建置方式時，以相同提交比對本機和兩份工作流程，並同步更新指引。
