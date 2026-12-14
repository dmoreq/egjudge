//! CLI contract: exit codes and the single-line JSON shape.
//!
//! Only paths that do not need a checkpoint run here, so the suite stays fast and
//! green on a clean clone.

use std::io::Write;
use std::process::{Command, Stdio};

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_eg-judge")
}

#[test]
fn help_lists_bi_encoder_subcommands() {
    let output = Command::new(binary()).arg("--help").output().expect("run");
    assert!(output.status.success());
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("similarity"), "{text}");
    assert!(text.contains("embed"), "{text}");
    assert!(text.contains("serve"), "{text}");
    assert!(text.contains("device-info"), "{text}");
    assert!(!text.contains("bench"), "{text}");
    assert!(!text.contains("--device-info"), "{text}");
    assert!(text.contains("[default: f16]"), "{text}");
    assert!(!text.contains("judge-duplicate"), "{text}");
    assert!(!text.contains("judge-supersede"), "{text}");
}

#[test]
fn missing_model_exits_six() {
    let output = Command::new(binary())
        .args([
            "similarity",
            "--text-a",
            "fn a() {}",
            "--text-b",
            "fn b() {}",
        ])
        .arg("--model")
        .arg("/nonexistent/eg-judge-model")
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(6));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("model error"), "{stderr}");
}

#[test]
fn empty_stdin_exits_one() {
    let output = Command::new(binary())
        .args(["similarity", "--model", "/nonexistent/eg-judge-model"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn")
        .wait_with_output()
        .expect("wait");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("invalid input"), "{stderr}");
}

/// `--stdin` must be a real flag: a valid NDJSON batch parses before the model
/// loads, so a missing checkpoint surfaces as exit 6, not a usage error.
#[test]
fn similarity_stdin_batch_reaches_model_load() {
    let mut child = Command::new(binary())
        .args([
            "similarity",
            "--stdin",
            "--model",
            "/nonexistent/eg-judge-model",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"{\"text_a\":\"a\",\"text_b\":\"b\"}\n")
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(6));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("model error"), "{stderr}");
}

#[test]
fn malformed_stdin_batch_exits_one_before_model_load() {
    let mut child = Command::new(binary())
        .args([
            "similarity",
            "--stdin",
            "--model",
            "/nonexistent/eg-judge-model",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"not json\n")
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("line 1"), "{stderr}");
}

/// The similarity stdin shape is `{"text_a","text_b"}`; legacy shapes must be rejected.
#[test]
fn similarity_stdin_rejects_non_text_shape() {
    let mut child = Command::new(binary())
        .args([
            "similarity",
            "--stdin",
            "--model",
            "/nonexistent/eg-judge-model",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"{\"old_note\":\"o\",\"new_note\":\"n\"}\n")
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("missing field 'text_a'"), "{stderr}");
}

#[test]
fn empty_batch_stdin_exits_one() {
    let output = Command::new(binary())
        .args([
            "similarity",
            "--stdin",
            "--model",
            "/nonexistent/eg-judge-model",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn")
        .wait_with_output()
        .expect("wait");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("no pairs on stdin"), "{stderr}");
}

#[test]
fn bad_device_is_usage_error() {
    let output = Command::new(binary())
        .args(["device-info", "--device", "tpu"])
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(2));
}

#[test]
fn bad_threshold_is_input_error() {
    let output = Command::new(binary())
        .args([
            "similarity",
            "--text-a",
            "a",
            "--text-b",
            "b",
            "--threshold",
            "1.5",
        ])
        .arg("--model")
        .arg("/nonexistent/eg-judge-model")
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(1));
}

#[test]
fn embed_stdin_batch_reaches_model_load() {
    let mut child = Command::new(binary())
        .args(["embed", "--stdin", "--model", "/nonexistent/eg-judge-model"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"{\"text\":\"hello\"}\n")
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(6));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("model error"), "{stderr}");
}

#[test]
fn embed_stdin_malformed_and_empty_exit_one_before_model_load() {
    let mut child = Command::new(binary())
        .args(["embed", "--stdin", "--model", "/nonexistent/eg-judge-model"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"{\"text\":\"  \"}\n")
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("the text is empty"), "{stderr}");

    let empty = Command::new(binary())
        .args(["embed", "--stdin", "--model", "/nonexistent/eg-judge-model"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn")
        .wait_with_output()
        .expect("wait");
    assert_eq!(empty.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&empty.stderr);
    assert!(stderr.contains("no texts on stdin"), "{stderr}");
}

#[test]
fn embed_stdin_conflicts_with_text() {
    let output = Command::new(binary())
        .args(["embed", "--stdin", "--text", "hi"])
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(2));
}

#[test]
fn languages_lists_a_bare_checkpoint_as_python() {
    let output = Command::new(binary())
        .arg("languages")
        .arg("--model")
        .arg("/nonexistent/eg-judge-model")
        .output()
        .expect("run");
    assert!(output.status.success(), "{:?}", output.status);
    let line = String::from_utf8_lossy(&output.stdout);
    let value: serde_json::Value = serde_json::from_str(line.trim()).expect("json");
    assert_eq!(value["default"], "python");
    assert_eq!(value["languages"][0]["language"], "python");
}

#[test]
fn unknown_language_exits_one_and_names_the_installed_set() {
    let output = Command::new(binary())
        .args([
            "similarity",
            "--language",
            "rust",
            "--text-a",
            "fn a() {}",
            "--text-b",
            "fn b() {}",
        ])
        .arg("--model")
        .arg("/nonexistent/eg-judge-model")
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("not installed"), "{stderr}");
    assert!(stderr.contains("python"), "{stderr}");
}

#[test]
fn language_flag_is_accepted_before_the_model_loads() {
    let output = Command::new(binary())
        .args([
            "similarity",
            "--language",
            "python",
            "--text-a",
            "fn a() {}",
            "--text-b",
            "fn b() {}",
        ])
        .arg("--model")
        .arg("/nonexistent/eg-judge-model")
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(6));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("model error"), "{stderr}");
}

#[test]
fn serve_recovers_from_malformed_and_oversized_lines_then_exits_zero_on_eof() {
    let mut child = Command::new(binary())
        .args(["serve", "--model", "/nonexistent/eg-judge-model"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        stdin.write_all(b"not-json\n").expect("write malformed");
        let oversized = vec![b'a'; 260 * 1024];
        stdin.write_all(&oversized).expect("write oversized");
        stdin.write_all(b"\n").expect("write newline");
    }
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "{stdout}");
    assert!(lines[0].contains("\"decision\":\"error\""), "{}", lines[0]);
    assert!(lines[1].contains("exceeds"), "{}", lines[1]);
}

#[test]
fn registry_rejects_traversal_backslash_absolute_and_symlink_escape() {
    let base = std::env::temp_dir().join(format!("eg-judge-reg-{}", std::process::id()));
    let outside = base.join("outside");
    let root = base.join("root");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::create_dir_all(root.join("ok")).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();

    for bad in ["/tmp", "../outside", r"sub\escape", "link"] {
        std::fs::write(
            root.join("index.json"),
            format!(r#"{{"schema":1,"languages":{{"python":{{"dir":{bad:?}}}}}}}"#),
        )
        .unwrap();
        let output = Command::new(binary())
            .args(["languages", "--model"])
            .arg(&root)
            .output()
            .expect("run");
        assert_eq!(output.status.code(), Some(1), "expected exit 1 for {bad}");
    }

    std::fs::create_dir_all(root.join("rust-6l")).unwrap();
    std::fs::write(
        root.join("index.json"),
        r#"{"schema":1,"languages":{"rust":{"dir":"rust-6l","threshold":0.53}}}"#,
    )
    .unwrap();
    let output = Command::new(binary())
        .args(["languages", "--model"])
        .arg(&root)
        .output()
        .expect("run");
    assert!(output.status.success());
    let text = String::from_utf8_lossy(&output.stdout);
    let val: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
    assert_eq!(val["default"], "rust");
    assert_eq!(val["languages"][0]["default"], true);
    assert_eq!(val["languages"][0]["max_len"], 512);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn device_info_surfaces_recipe_threshold() {
    let dir = std::env::temp_dir().join(format!("eg-judge-recipe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let recipe = dir.join("recipe.json");
    std::fs::write(&recipe, r#"{"threshold":0.61}"#).unwrap();
    let output = Command::new(binary())
        .args([
            "device-info",
            "--model",
            "/nonexistent/eg-judge-model",
            "--recipe",
        ])
        .arg(&recipe)
        .output()
        .expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    let val: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
    for key in ["recipe_threshold", "effective_threshold"] {
        let got = val[key].as_f64().unwrap_or_else(|| panic!("{key}: {text}"));
        assert!((got - 0.61).abs() < 1e-6, "{key}: {text}");
    }
}

#[test]
fn device_info_reports_language_threshold_and_keeps_its_keys() {
    // A registry `threshold` outranks `--recipe`, so both keys must show the winning value while
    // the pre-existing keys stay in place.
    let dir = std::env::temp_dir().join(format!("eg-judge-reg-recipe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("python-6l")).unwrap();
    std::fs::write(
        dir.join("index.json"),
        r#"{"schema":1,"default":"python","languages":{"python":{"dir":"python-6l","threshold":0.52}}}"#,
    )
    .unwrap();
    let recipe = dir.join("recipe.json");
    std::fs::write(&recipe, r#"{"threshold":0.91}"#).unwrap();
    let output = Command::new(binary())
        .args(["device-info", "--recipe"])
        .arg(&recipe)
        .arg("--model")
        .arg(&dir)
        .output()
        .expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    let val: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
    assert_eq!(val["language"], "python", "{text}");
    for key in ["device", "model", "checkpoint", "max_len"] {
        assert!(val.get(key).is_some(), "{key} missing: {text}");
    }
    for key in ["recipe_threshold", "effective_threshold"] {
        let got = val[key].as_f64().unwrap_or_else(|| panic!("{key}: {text}"));
        assert!((got - 0.52).abs() < 1e-9, "{key}: {text}");
    }
}

#[test]
fn serve_rejects_zero_max_loaded() {
    let output = Command::new(binary())
        .args([
            "serve",
            "--max-loaded",
            "0",
            "--model",
            "/nonexistent/eg-judge-model",
        ])
        .stdin(Stdio::null())
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(1));
}

#[test]
fn serve_reports_invalid_utf8_and_keeps_the_session() {
    // The decode fails before any checkpoint work, so no model is required.
    let mut child = Command::new(binary())
        .args(["serve", "--model", "/nonexistent/eg-judge-model"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn");
    let mut stdin = child.stdin.take().expect("stdin");
    stdin
        .write_all(b"{\"text\":\"\xff\xfe\"}\n")
        .expect("write invalid utf8");
    stdin.write_all(b"not-json\n").expect("write malformed");
    drop(stdin);
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "{stdout}");
    assert!(lines[0].contains("\"decision\":\"error\""), "{}", lines[0]);
    assert!(lines[0].contains("UTF-8"), "{}", lines[0]);
    assert!(lines[1].contains("\"decision\":\"error\""), "{}", lines[1]);
}

#[test]
fn serve_warmup_loads_before_reading_stdin() {
    let output = Command::new(binary())
        .args([
            "serve",
            "--warmup",
            "--device",
            "cpu",
            "--model",
            "/nonexistent/eg-judge-model",
        ])
        .stdin(Stdio::null())
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(6));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("model error"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
