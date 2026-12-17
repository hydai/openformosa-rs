//! Fresh processes, empty environment, no Python executable on PATH.
use std::process::{Command, Output};

fn run(args: &[&str], expected: i32) -> Output {
    let output = Command::new(env!("CARGO_BIN_EXE_openformosa-rs"))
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

#[test]
fn flash_cli() {
    let base = ["asr", "--input", "-"];
    run(&base, 2);
    run(&[&base[..], &["--model", "missing"]].concat(), 3);
    run(
        &[&base[..], &["--model", "missing", "--device", "coreml"]].concat(),
        4,
    );
    run(
        &[&base[..], &["--model", "missing", "--tensor-ops"]].concat(),
        2,
    );
    run(&[&base[..], &["--features-only", "--stream"]].concat(), 2);
    let report = run(&[&base[..], &["--features-only"]].concat(), 0);
    let meta: serde_json::Value = serde_json::from_slice(&report.stdout).unwrap();
    assert_eq!(meta["encoder_frames"], 0);
    assert_eq!(meta["type"], "features");
}

#[test]
#[ignore = "requires synthetic Flash WAV"]
fn flash_wave() {
    let dir = std::env::var_os("FLASH_TEST_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.local/flash-v2")
        });
    let out = run(
        &[
            "asr",
            "--input",
            dir.join("noise.wav").to_str().unwrap(),
            "--features-only",
        ],
        0,
    );
    let meta: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/flash-synthetic.json")).unwrap();
    assert_eq!(meta["pcm_i16_sha256"], fixture["wave_i16_sha256"]);
    assert_eq!(meta["mel_shape"], serde_json::json!([301, 128]));
    assert_eq!(meta["encoder_frames"], 151);
    assert_eq!(meta["eof_frames"], 24);
    run(
        &["asr", "--input", "-", "--model", dir.to_str().unwrap()],
        3,
    );
}

#[test]
fn blackbear_rejects_invalid_flags_and_missing_snapshot() {
    let base = ["blackbear", "--model", "missing", "--input", "-"];
    for (flags, code) in [
        (vec![], 3),
        (vec!["--max-new-tokens", "0"], 2),
        (vec!["--device", "coreml"], 4),
        (vec!["--tensor-ops"], 2),
        (vec!["--replay"], 2),
        (vec!["--instruction", "text", "--hotword", "語音"], 2),
    ] {
        run(&[&base[..], &flags].concat(), code);
    }
}
