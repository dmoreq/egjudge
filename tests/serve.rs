//! `serve` protocol contract: exit codes, warmup, LRU bound, and strict UTF-8 lines.
//!
//! These paths fail before a checkpoint loads, so the suite stays fast on a clean clone.

use std::io::Write;
use std::process::{Command, Stdio};

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_eg-judge")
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
fn serve_stats_op_succeeds_without_model() {
    let mut child = Command::new(binary())
        .args(["serve", "--model", "/nonexistent/eg-judge-model"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        stdin
            .write_all(b"{\"op\":\"stats\"}\n")
            .expect("write stats");
    }
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout.lines().next().expect("stats line");
    assert!(line.contains("\"max_loaded\":3"), "{line}");
    assert!(line.contains("\"cache\":"), "{line}");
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
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--max-loaded"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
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

#[test]
fn serve_accepts_no_cache_flag_and_exits_zero_on_eof() {
    let child = Command::new(binary())
        .args([
            "serve",
            "--no-cache",
            "--model",
            "/nonexistent/eg-judge-model",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    let output = child.wait_with_output().expect("wait");
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
