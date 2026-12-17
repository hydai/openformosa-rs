//! Exercise the actual stdio boundary. Only the ignored tests require model files.
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc::{self, Receiver},
    thread,
    time::Duration,
};

const BIN: &str = env!("CARGO_BIN_EXE_openformosa-mcp");
const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

struct Client {
    server: Child,
    lines: Receiver<String>,
    seq: usize,
}

impl Client {
    fn new(root: &Path, flags: &[&str]) -> Self {
        Self::spawn(
            Command::new(BIN)
                .current_dir(ROOT)
                .arg("--models-dir")
                .arg(root)
                .args(flags),
        )
    }

    fn spawn(command: &mut Command) -> Self {
        let mut server = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let out = server.stdout.take().unwrap();
        let (tx, lines) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(out).lines() {
                if tx.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        Self {
            server,
            lines,
            seq: 0,
        }
    }

    fn send(&mut self, message: Value) {
        writeln!(self.server.stdin.as_mut().unwrap(), "{message}").unwrap();
    }

    fn rpc(&mut self, method: &str, params: Value) -> Value {
        self.seq += 1;
        self.send(json!({"jsonrpc":"2.0", "id":self.seq, "method":method, "params":params}));
        let reply = self.receive();
        assert_eq!(reply["id"], self.seq);
        reply
    }

    fn receive(&self) -> Value {
        let line = self
            .lines
            .recv_timeout(Duration::from_secs(90))
            .expect("missing reply");
        let reply: Value = serde_json::from_str(&line).expect("stdout must contain only JSON-RPC");
        assert_eq!(reply["jsonrpc"], "2.0");
        reply
    }

    fn initialize(&mut self) {
        let init = self.rpc(
            "initialize",
            json!({"protocolVersion":"2025-11-25",
            "clientInfo":{"name":"stdio-test","version":"1"},"capabilities":{}}),
        );
        assert_eq!(init["result"]["serverInfo"]["name"], "openformosa-mcp");
        assert!(init["result"]["capabilities"]["tools"].is_object());
        self.send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
    }

    fn call(&mut self, name: &str, args: Value) -> Value {
        let mut reply = self.rpc("tools/call", json!({"name":name,"arguments":args}));
        assert!(reply.get("error").is_none(), "{reply}");
        reply["result"].take()
    }

    fn finish(mut self) {
        self.server.stdin.take();
        for _ in 0..100 {
            if let Some(status) = self.server.try_wait().unwrap() {
                assert!(status.success());
                return;
            }
            thread::sleep(Duration::from_millis(50));
        }
        panic!("server still running after stdin EOF");
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.server.kill();
        let _ = self.server.wait();
    }
}

fn fixtures() -> tempfile::TempDir {
    let temp = tempfile::tempdir().unwrap();
    for path in [
        "blackbear-flash-fp32/manifest.json",
        "magpie-fp32/export.json",
        "barbet-sft-75c13b1/model.safetensors",
        "sikadeer-e6c04dc/model.safetensors",
    ] {
        let file = temp.path().join(path);
        fs::create_dir(file.parent().unwrap()).unwrap();
        fs::write(file, b"invalid").unwrap();
    }
    temp
}

#[test]
fn generated_config_relaunches_from_another_directory() {
    let root = fixtures();
    fs::create_dir(root.path().join("input files")).unwrap();
    let printed = Command::new(BIN)
        .current_dir(root.path())
        .args([
            "--models-dir",
            ".",
            "--input-dir",
            "input files",
            "--models",
            "flash",
            "--device",
            "cpu",
            "--idle-seconds",
            "5",
            "--batch-mode",
            "continuous",
            "--max-resident",
            "2",
            "--budget-mib",
            "8192",
            "--preload",
            "flash",
            "--print-config",
        ])
        .output()
        .unwrap();
    assert!(printed.status.success());
    let config: Value = serde_json::from_slice(&printed.stdout).unwrap();
    let server = &config["mcpServers"]["openformosa"];
    assert_eq!(
        Path::new(server["command"].as_str().unwrap()),
        Path::new(BIN).canonicalize().unwrap()
    );
    let args: Vec<_> = server["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap())
        .collect();
    assert!(args.windows(2).any(|w| w == ["--device", "cpu"]));
    assert!(args.windows(2).any(|w| w == ["--idle-seconds", "5"]));
    assert!(args.windows(2).any(|w| w == ["--batch-mode", "continuous"]));
    assert!(args.windows(2).any(|w| w == ["--preload", "flash"]));
    let status = Command::new(server["command"].as_str().unwrap())
        .current_dir(ROOT)
        .args(args)
        .arg("--print-config")
        .output()
        .unwrap();
    assert!(status.status.success());
    assert_eq!(status.stdout, printed.stdout);
}

#[test]
fn invalid_shared_configuration_fails_before_loading() {
    use std::os::unix::fs::PermissionsExt;
    let root = fixtures();
    let socket = root.path().join("m.sock");
    let check = |args: &[&str], reason: &str| {
        let output = Command::new(BIN)
            .arg("--models-dir")
            .arg(root.path())
            .args(["--models", "barbet,v1", "--listen"])
            .arg(&socket)
            .args(args)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success() && stderr.contains(reason),
            "{stderr}"
        );
        assert!(output.stdout.is_empty());
    };
    fs::set_permissions(root.path(), fs::Permissions::from_mode(0o755)).unwrap();
    check(&["--print-config"], "private socket directory");
    fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
    check(
        &["--preload", "barbet,v1", "--max-resident", "1"],
        "max-resident",
    );
    check(&["--preload", "barbet,barbet"], "duplicate");
    check(&["--preload", "flash"], "disabled");
    check(
        &["--preload", "barbet", "--budget-mib", "9215"],
        "model budget",
    );
    check(&["--batch-size", "5"], "batch-size");
    check(&["--batch-wait-ms", "51"], "batch-wait-ms");
    check(&["--parallelism", "0"], "parallelism");
    check(&["--preload", "barbet", "--budget-mib", "9216"], "Error:");
    assert!(!socket.exists());
    fs::write(&socket, b"keep").unwrap();
    check(
        &["--preload", "barbet", "--budget-mib", "9216"],
        "Cannot bind socket",
    );
    assert_eq!(fs::read(&socket).unwrap(), b"keep");
}

#[test]
fn bridges_share_a_daemon_and_disconnect_independently() {
    use std::os::unix::fs::PermissionsExt;
    let root = fixtures();
    fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let socket = root.path().canonicalize().unwrap().join("m.sock");
    let mut serve = Command::new(BIN);
    serve
        .arg("--models-dir")
        .arg(root.path())
        .args(["--models", "barbet", "--budget-mib", "9215", "--listen"])
        .arg(&socket);
    let printed = Command::new(BIN)
        .args(serve.get_args())
        .arg("--print-config")
        .output()
        .unwrap();
    assert!(printed.status.success());
    let config: Value = serde_json::from_slice(&printed.stdout).unwrap();
    let entry = &config["mcpServers"]["openformosa"];
    assert_eq!(entry["args"], json!(["connect", socket]));
    let mut daemon = Client::spawn(&mut serve);
    for _ in 0..250 {
        if socket.exists() {
            break;
        }
        assert!(daemon.server.try_wait().unwrap().is_none());
        thread::sleep(Duration::from_millis(20));
    }
    let bridge = || {
        let mut c = Client::spawn(
            Command::new(entry["command"].as_str().unwrap()).args(
                entry["args"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap()),
            ),
        );
        c.initialize();
        c
    };
    let mut first = bridge();
    let mut second = bridge();
    assert_eq!(
        fs::metadata(&socket).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let rejected = first.call("generate_text", json!({"prompt":"abc"}));
    assert!(
        rejected["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("budget")
    );
    first.finish();
    let info = second.call("list_models", json!({}));
    assert_eq!(info["structuredContent"]["models"], json!(["barbet"]));
    assert_eq!(info["structuredContent"]["cache"]["loads"], 0);
    assert_eq!(info["structuredContent"]["cache"]["budget_mib"], 9215);
    // SAFETY: the child has not been reaped, so its PID cannot have been reused.
    assert_eq!(
        unsafe { libc::kill(daemon.server.id() as i32, libc::SIGTERM) },
        0
    );
    daemon.finish();
    assert!(!socket.exists());
    // The bridge should exit even if its stdio peer hasn't closed stdin.
    for _ in 0..100 {
        if let Some(status) = second.server.try_wait().unwrap() {
            assert!(status.success());
            return;
        }
        thread::sleep(Duration::from_millis(25));
    }
    panic!("bridge did not exit on server disconnect");
}

#[test]
fn discovery_and_failed_calls_need_no_weights() {
    let root = fixtures();
    let mut c = Client::new(
        root.path(),
        &["--models", "flash,v1", "--input-dir", "docs/demos"],
    );
    c.initialize();
    let list = c.rpc("tools/list", json!({}));
    let tools = list["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 3);
    for (name, model) in [("transcribe_audio", "flash"), ("synthesize_speech", "v1")] {
        let spec = tools.iter().find(|t| t["name"] == name).unwrap();
        let schema = &spec["inputSchema"]["properties"]["model"];
        assert_eq!(schema["enum"], json!([model]));
        assert_eq!(schema["default"], model);
    }
    for args in [
        json!({"filename":"../bluemagpie-v2.wav"}),
        json!({"filename":"bluemagpie-v1.wav"}),
        json!({"filename":"bluemagpie-v2.wav","model":"blackbear"}),
        json!({"filename":"bluemagpie-v2.wav","language":"unsupported"}),
        json!({"filename":"bluemagpie-v2.wav"}),
    ] {
        let result = c.call("transcribe_audio", args);
        assert_eq!(result["isError"], true);
        assert!(!result.to_string().contains(root.path().to_str().unwrap()));
    }
    for args in [
        json!({"text":"好","speaker":"research"}),
        json!({"text":"好","output":"out.wav"}),
        json!({"text":"好".repeat(81)}),
        json!({"text":"好","model":"flash"}),
    ] {
        assert_eq!(c.call("synthesize_speech", args)["isError"], true);
    }
    assert!(
        c.rpc(
            "tools/call",
            json!({"name":"generate_text","arguments":{"prompt":"hello"}})
        )["error"]
            .is_object()
    );
    assert_eq!(
        c.call("list_models", json!({}))["structuredContent"]["models"],
        json!(["flash", "v1"])
    );
    c.finish();
}

#[test]
fn stateless_discovery_hides_file_tools_without_input_directory() {
    let root = fixtures();
    let mut c = Client::new(root.path(), &[]);
    let meta = json!({"io.modelcontextprotocol/protocolVersion":"2026-07-28",
        "io.modelcontextprotocol/clientInfo":{"name":"native-test","version":"1"},
        "io.modelcontextprotocol/clientCapabilities":{}});
    let info = c.rpc("server/discover", json!({"_meta":meta}));
    assert_eq!(
        info["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"],
        "openformosa-mcp"
    );
    let list = c.rpc("tools/list", json!({"_meta":meta}));
    let names: Vec<_> = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["list_models", "synthesize_speech", "generate_text"]);
    let result = c.rpc(
        "tools/call",
        json!({"_meta":meta,"name":"list_models","arguments":{}}),
    );
    assert_eq!(
        result["result"]["structuredContent"]["models"],
        json!(["v1", "barbet"])
    );
    c.finish();
}

#[test]
#[ignore = "requires the pinned local Flash snapshot"]
fn cpu_cache_and_idle_expiry() {
    let mut c = Client::new(
        Path::new(".local"),
        &[
            "--input-dir",
            "docs/demos",
            "--models",
            "flash",
            "--device",
            "cpu",
            "--idle-seconds",
            "1",
        ],
    );
    c.initialize();
    for (i, hit) in [false, true, false].into_iter().enumerate() {
        if i == 2 {
            thread::sleep(Duration::from_millis(1300));
        }
        let reply = c.call("transcribe_audio", json!({"filename":"bluemagpie-v2.wav"}));
        let data = &reply["structuredContent"];
        assert_eq!(data["text"], "早安今天一起去花蓮看海");
        assert_eq!(data["backend"], "cpu");
        assert_eq!(data["cache_hit"], hit);
    }
    c.finish();
}

#[test]
#[ignore = "requires Metal and the pinned local Flash snapshot"]
fn concurrent_clients_have_separate_model_caches() {
    let mut clients = [(); 2].map(|_| {
        let mut client = Client::new(
            Path::new(".local"),
            &[
                "--input-dir",
                "docs/demos",
                "--models",
                "flash",
                "--device",
                "metal",
            ],
        );
        client.initialize();
        client
    });
    // Queue both rounds before reading any reply. JSON-RPC permits reordering.
    for id in [2, 3] {
        for client in &mut clients {
            client.send(json!({
                "jsonrpc": "2.0", "id": id, "method": "tools/call",
                "params": {"name":"transcribe_audio", "arguments":{"filename":"bluemagpie-v2.wav"}}
            }));
        }
    }
    for client in clients {
        let mut ids = Vec::new();
        let mut hits = Vec::new();
        for _ in 0..2 {
            let reply = client.receive();
            let data = &reply["result"]["structuredContent"];
            assert_eq!(data["text"], "早安今天一起去花蓮看海");
            assert!(data["backend"].as_str().unwrap().starts_with("metal:"));
            ids.push(reply["id"].as_u64().unwrap());
            hits.push(data["cache_hit"].as_bool().unwrap());
        }
        ids.sort_unstable();
        hits.sort_unstable();
        assert_eq!(ids, [2, 3]);
        assert_eq!(hits, [false, true]);
        client.finish();
    }
}

#[cfg(feature = "ocr")]
#[test]
#[ignore = "requires Metal, OpenCV 5 and all six local models"]
fn native_demos() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    let mut c = Client::new(Path::new(".local"), &["--input-dir", "docs/demos"]);
    c.initialize();
    assert_eq!(
        c.call("list_models", json!({}))["structuredContent"]["models"],
        json!(["flash", "blackbear", "v2", "v1", "barbet", "sikadeer"])
    );
    let sentence = "早安，今天我們一起去花蓮看海。";
    for (name, args, expected, hit) in [
        (
            "transcribe_audio",
            json!({"filename":"bluemagpie-v2.wav"}),
            "早安今天一起去花蓮看海",
            false,
        ),
        (
            "transcribe_audio",
            json!({"filename":"bluemagpie-v2.wav"}),
            "早安今天一起去花蓮看海",
            true,
        ),
        (
            "transcribe_audio",
            json!({"filename":"bluemagpie-v2.wav","model":"blackbear"}),
            sentence,
            false,
        ),
        (
            "transcribe_audio",
            json!({"filename":"bluemagpie-v2.wav"}),
            "早安今天一起去花蓮看海",
            false,
        ),
        (
            "generate_text",
            json!({"prompt":"搭上開往花蓮的火車，窗外的","max_new_tokens":8}),
            "景色，讓我想起小時候的回憶。",
            false,
        ),
        (
            "ocr_image",
            json!({"filename":"hualien.png"}),
            "花蓮海線小旅行\n集合時間 上午九點\n集合地點 花蓮車站",
            false,
        ),
    ] {
        let result = c.call(name, args);
        let data = &result["structuredContent"];
        eprintln!("{name} {data}");
        assert_eq!(result["isError"], false);
        assert_eq!(data["text"], expected);
        assert_eq!(data["cache_hit"], hit);
        assert!(
            data["backend"]
                .as_str()
                .unwrap()
                .to_lowercase()
                .contains("metal")
        );
    }
    for (model, rate) in [("v1", 48000), ("v2", 16000)] {
        let result = c.call("synthesize_speech", json!({"text":sentence,"model":model}));
        let data = &result["structuredContent"];
        eprintln!("synthesize_speech {data}");
        assert_eq!(result["isError"], false);
        assert_eq!(data["sample_rate"], rate);
        assert!(
            data["backend"]
                .as_str()
                .unwrap()
                .to_lowercase()
                .contains("metal")
        );
        if model == "v2" {
            assert_eq!(data["watermark"], "AudioSeal");
        }
        let audio = &result["content"][1];
        assert_eq!(audio["type"], "audio");
        assert_eq!(audio["mimeType"], "audio/wav");
        let wav = STANDARD.decode(audio["data"].as_str().unwrap()).unwrap();
        let demo =
            fs::read(Path::new(ROOT).join(format!("docs/demos/bluemagpie-{model}.wav"))).unwrap();
        assert_eq!(
            openformosa_rs_runtime::sha256(&wav),
            openformosa_rs_runtime::sha256(&demo)
        );
    }
    c.finish();
}
