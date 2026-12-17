//! Fresh processes, empty environment, no Python executable on PATH.
use std::process::{Command, Output};

fn run(args: &[&str], expected: i32) -> Output {
    let output = Command::new(env!("CARGO_BIN_EXE_openformosa"))
        .env_clear()
        .env("PATH", "/nonexistent")
        .args(args)
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(expected),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    if expected != 0 {
        assert!(output.stdout.is_empty());
        assert!(!output.stderr.is_empty());
    }
    output
}

#[test]
fn bad_input_and_missing_model() {
    run(&["run", "--model", "missing", "--device", "invalid"], 2);
    run(&["inspect", "--model", "missing"], 3);
}

#[test]
#[ignore = "requires pinned model weights"]
fn offline_cli() {
    let model = std::env::var("BARBET_MODEL").unwrap_or_else(|_| {
        format!(
            "{}/../../.local/barbet-sft-75c13b1",
            env!("CARGO_MANIFEST_DIR")
        )
    });
    let report = run(&["inspect", "--model", &model, "--prompt", "臺灣的玉山"], 0);
    let inventory: serde_json::Value = serde_json::from_slice(&report.stdout).unwrap();
    assert_eq!(inventory["tensor_count"], 391);
    assert_eq!(
        inventory["input_ids"],
        serde_json::json!([15459, 354, 98977])
    );
    let base = ["run", "--model", &model, "--prompt", "臺灣最高的山是"];
    for (flags, code) in [
        (vec!["--device", "cpu", "--max-new-tokens", "8193"], 2),
        (vec!["--device", "coreml"], 4),
        (vec!["--device", "cpu", "--budget-mib", "1"], 5),
    ] {
        run(&[&base[..], &flags].concat(), code);
    }
    let output = run(
        &[&base[..], &["--device", "cpu", "--max-new-tokens", "32"]].concat(),
        0,
    );
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/barbet-short.json")).unwrap();
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        format!("{}\n", fixture["cases"][0]["text"].as_str().unwrap())
    );
}
