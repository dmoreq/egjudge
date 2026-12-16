//! Unit and integration tests for `engram_judge_core`: f16, Matryoshka truncation,
//! deterministic behavioral veto modes, and registry model_stamp tracking.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use engram_judge::f16::{
    decode_f16_le, dot_f16_le, dot_f32_f16_le, encode_f16_le, truncate_and_renorm,
};
use engram_judge::languages::Registry;
use engram_judge::veto::{check_veto, normalize_snippet, single_site_veto, VetoMode, VetoReason};

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "engram-judge-core-test-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn f16_codec_and_matryoshka_truncation() {
    let mut a: Vec<f32> = (0..384).map(|i| (i as f32 * 0.13).sin()).collect();
    let mut b: Vec<f32> = (0..384).map(|i| (i as f32 * 0.17).cos()).collect();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    for x in &mut a {
        *x /= na;
    }
    for x in &mut b {
        *x /= nb;
    }
    let exact: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    let enc_a = encode_f16_le(&a);
    let enc_b = encode_f16_le(&b);
    assert!((dot_f16_le(&enc_a, &enc_b) - exact).abs() < 1e-3);
    assert!((dot_f32_f16_le(&a, &enc_b) - exact).abs() < 1e-3);
    assert_eq!(decode_f16_le(&enc_a).len(), 384);

    let trunc = truncate_and_renorm(&a, 128).expect("valid 128d truncation");
    assert_eq!(trunc.len(), 128);
    let norm = trunc.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5);
    assert!(truncate_and_renorm(&a, 0).is_none());
    assert!(truncate_and_renorm(&a, 385).is_none());
}

#[test]
fn single_site_veto_catches_mutants_and_spares_pure_renames() {
    // Operator swap
    assert!(single_site_veto(
        "def ok(x, y): return x + y",
        "def ok(x, y): return x - y",
        "python"
    ));
    // Literal bump
    assert!(single_site_veto(
        "fn limit(x: i32) -> bool { x > 10 }",
        "fn limit(value: i32) -> bool { value > 11 }",
        "rust"
    ));
    // Negation flip
    assert!(single_site_veto(
        "def flag(x): return x > 0",
        "def flag(x): return not x > 0",
        "python"
    ));
    // Connector swap
    assert!(single_site_veto(
        "fn check(a: bool, b: bool, c: bool) -> bool { a && b && c }",
        "fn check(a: bool, b: bool, c: bool) -> bool { a || b || c }",
        "rust"
    ));
    // Pure alpha-renamed clone must NOT be vetoed
    assert!(!single_site_veto(
        "fn total(xs: &[i32]) -> i32 { let mut s = 0; for x in xs { s += *x; } s }",
        "fn sum_all(arr: &[i32]) -> i32 { let mut acc = 0; for v in arr { acc += *v; } acc }",
        "rust"
    ));
    // Rust lifetime `'a` must NOT be parsed as a string/char literal
    let toks = normalize_snippet("fn borrow<'a>(x: &'a str) -> &'a str { x }", "rust");
    assert!(!toks.iter().any(|t| t.starts_with('"')), "{toks:?}");
    // Python f-string interpolation rename must NOT trigger a false-positive veto
    assert!(!single_site_veto(
        "def warn(ver): return f\"old {ver} ok\"",
        "def warn(ver_v0): return f'old {ver_v0} ok'",
        "python"
    ));
    // Python adjacent multi-line string concatenation + single-site mutant MUST veto
    assert!(single_site_veto(
        "def g(x):\n    if not isinstance(x, str):\n        return \"hello \" f\"world {x}\"\n    return x",
        "def g(x):\n    if not not isinstance(x, str):\n        return f\"hello world {x}\"\n    return x",
        "python"
    ));
}

#[test]
fn structural_veto_catches_early_return_and_try_operator_divergence() {
    let a = "fn parse_score(raw: &str, bias: i32, scale: i32, min_val: i32, max_val: i32, bonus: i32) -> i32 {\n    let trimmed = raw.trim();\n    if trimmed.is_empty() { return 0; }\n    let base = trimmed.len() as i32;\n    let weighted = base * scale + bias;\n    let adjusted = weighted + bonus - 1;\n    let floored = if adjusted < min_val { min_val } else { adjusted };\n    let capped = if floored > max_val { max_val } else { floored };\n    capped + bias\n}";
    let b = "fn parse_score(raw: &str, bias: i32, scale: i32, min_val: i32, max_val: i32, bonus: i32) -> i32 {\n    let trimmed = raw.trim();\n    let base = trimmed.len() as i32;\n    let weighted = base * scale + bias;\n    let adjusted = weighted + bonus - 1;\n    let floored = if adjusted < min_val { min_val } else { adjusted };\n    let capped = if floored > max_val { max_val } else { floored };\n    capped + bias\n}";
    assert_eq!(
        check_veto(a, b, "rust", VetoMode::SingleSite),
        VetoReason::None
    );
    assert_eq!(
        check_veto(a, b, "rust", VetoMode::Structural),
        VetoReason::ControlFlowDivergence
    );
    assert_eq!(check_veto(a, b, "rust", VetoMode::Off), VetoReason::None);
}

#[test]
fn registry_tracks_model_stamp_changes() {
    let dir = TempDir::new("reg-stamp");
    let py_dir = dir.path().join("python-6l");
    fs::create_dir_all(&py_dir).unwrap();
    fs::write(py_dir.join("model.safetensors"), b"weights-v1").unwrap();
    fs::write(py_dir.join("lazy.json"), br#"{"checkpoint":"py-v1"}"#).unwrap();
    fs::write(
        dir.path().join("index.json"),
        br#"{"schema":1,"default":"python","languages":{"python":{"dir":"python-6l","checkpoint":"py-v1","threshold":0.55,"max_len":512}}}"#,
    )
    .unwrap();

    let reg1 = Registry::load(dir.path()).unwrap();
    let lang1 = reg1.resolve(Some("python")).unwrap();
    assert!(
        lang1.model_stamp.contains("python|py-v1|0.5500|512|"),
        "{}",
        lang1.model_stamp
    );

    fs::write(
        dir.path().join("index.json"),
        br#"{"schema":1,"default":"python","languages":{"python":{"dir":"python-6l","checkpoint":"py-v1","threshold":0.60,"max_len":512}}}"#,
    )
    .unwrap();
    let reg2 = Registry::load(dir.path()).unwrap();
    assert!(reg1.stamps_differ(&reg2));
}
