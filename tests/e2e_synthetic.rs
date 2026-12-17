//! End-to-end contract on synthetic checkpoints.
//!
//! Builds one tiny deterministic ModernBERT (`vocab 16`, `hidden 8`, 2 heads, 2 layers) twice,
//! as an F16 SafeTensors checkpoint and as a per-row INT8 one (`*.q8` U8 + `*.scale` F32), then
//! drives the real binary on CPU through `similarity`, `embed`, and `serve`, and checks that the
//! two quantisation arms agree.
//!
//! The fixture writes only inside a PID-scoped `std::env::temp_dir()` subtree and removes it on
//! drop, so the suite never touches the network or a user checkpoint.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use candle_core::{DType, Device, Tensor};
use serde_json::Value;

const VOCAB_SIZE: usize = 16;
const HIDDEN_SIZE: usize = 8;
const INTERMEDIATE_SIZE: usize = 16;
const LAYER_COUNT: usize = 2;
const SEED: u64 = 0x5eed_0000_0000_0001;
const TEXT: &str = "fn alpha beta sum";

/// 24-bit uniform generator. `rand` is deliberately avoided so a run is reproducible byte for
/// byte across machines and candle versions.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let high = (self.0 >> 40) as u32;
        high as f32 / 16_777_216.0
    }
}

const ENCODER_CONFIG: &str = r#"{
  "vocab_size": 16,
  "hidden_size": 8,
  "num_hidden_layers": 2,
  "num_attention_heads": 2,
  "intermediate_size": 16,
  "global_attn_every_n_layers": 2,
  "local_attention": 16,
  "layer_norm_eps": 1e-5,
  "cls_token_id": 1,
  "sep_token_id": 2,
  "layer_types": ["full_attention", "sliding_attention"]
}"#;

/// Empty `weight_prefix`: the loader's `qualify` keeps bare ModernBERT names when it is empty.
const LAZY_META: &str = r#"{"checkpoint": "synthetic-2l", "weight_prefix": "", "pooling": "cls"}"#;

const INDEX: &str = r#"{
  "schema": 1,
  "default": "python",
  "languages": {
    "python": {"dir": "python", "checkpoint": "synthetic-2l", "threshold": 0.5, "max_len": 64},
    "rust": {"dir": "rust", "checkpoint": "synthetic-2l", "threshold": 0.5, "max_len": 64}
  }
}"#;

/// Minimal WordLevel tokenizer: `[UNK]`, `[CLS]`, `[SEP]` plus a few code words.
const TOKENIZER: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "[UNK]": 0, "[CLS]": 1, "[SEP]": 2,
      "fn": 3, "let": 4, "for": 5, "in": 6, "alpha": 7, "beta": 8,
      "gamma": 9, "delta": 10, "sum": 11, "x": 12, "y": 13, "acc": 14, "return": 15
    },
    "unk_token": "[UNK]"
  }
}"#;

const TOKENIZER_CONFIG: &str = r#"{"cls_token": "[CLS]", "sep_token": "[SEP]"}"#;

/// Quantisation arm written on disk: pure F16, or per-row INT8 for every 2-D weight.
#[derive(Clone, Copy)]
enum Quant {
    F16,
    Int8,
}

impl Quant {
    fn store(self, weights: &HashMap<String, Tensor>) -> HashMap<String, Tensor> {
        let mut stored = HashMap::with_capacity(weights.len() * 2);
        for (name, tensor) in weights {
            match self {
                Self::F16 => {
                    stored.insert(name.clone(), to_f16(tensor));
                }
                // Norms and biases stay dense: the loader's `unpack_int8` treats a `.q8`
                // tensor as one row per leading dimension, so 1-D tensors cannot round-trip.
                Self::Int8 if tensor.dims().len() == 2 => {
                    let (q8, scale) = quantise_rows(tensor);
                    stored.insert(format!("{name}.q8"), q8);
                    stored.insert(format!("{name}.scale"), scale);
                }
                Self::Int8 => {
                    stored.insert(name.clone(), to_f16(tensor));
                }
            }
        }
        stored
    }
}

fn to_f16(tensor: &Tensor) -> Tensor {
    tensor.to_dtype(DType::F16).expect("f16 cast")
}

/// Per-row symmetric INT8: `scale = max|row| / 127`, signed bytes stored in two's complement
/// (`-127` becomes `129`), which is what `dequant_u8_rows` subtracts 256 from.
fn quantise_rows(tensor: &Tensor) -> (Tensor, Tensor) {
    let rows = tensor.dim(0).expect("row count");
    let cols = tensor.dim(1).expect("column count");
    let values = tensor
        .to_dtype(DType::F32)
        .expect("f32 weights")
        .to_vec2::<f32>()
        .expect("2-D weights");
    let mut bytes = Vec::with_capacity(rows * cols);
    let mut scales = Vec::with_capacity(rows);
    for row in &values {
        let max = row.iter().fold(0f32, |acc, value| acc.max(value.abs()));
        let scale = (max / 127.0).max(1e-8);
        for value in row {
            let signed = (value / scale).round().clamp(-127.0, 127.0) as i8;
            bytes.push(signed as u8);
        }
        scales.push(scale);
    }
    assert!(
        bytes.iter().any(|byte| *byte >= 128),
        "a symmetric INT8 fixture must store at least one negative value as a U8 >= 128"
    );
    let device = &Device::Cpu;
    let q8 = Tensor::from_vec(bytes, (rows, cols), device).expect("q8 tensor");
    let scale = Tensor::from_vec(scales, rows, device).expect("scale tensor");
    (q8, scale)
}

fn ones(size: usize) -> Tensor {
    Tensor::ones(size, DType::F32, &Device::Cpu).expect("ones")
}

fn zeros(size: usize) -> Tensor {
    Tensor::zeros(size, DType::F32, &Device::Cpu).expect("zeros")
}

fn random(rng: &mut Lcg, dims: &[usize], amplitude: f32) -> Tensor {
    let count: usize = dims.iter().product();
    let values: Vec<f32> = (0..count)
        .map(|_| (rng.unit() * 2.0 - 1.0) * amplitude)
        .collect();
    Tensor::from_vec(values, dims.to_vec(), &Device::Cpu).expect("synthetic weight")
}

/// Weight names and shapes exactly as `src/model/encoder.rs` and `src/model/mod.rs` request them
/// under an empty prefix. Norm weights are 1 and biases 0 so the pooled vector is never the zero
/// vector, which `l2_normalize` would otherwise turn into a unit-norm failure.
fn synthetic_weights() -> HashMap<String, Tensor> {
    let mut rng = Lcg::new(SEED);
    let mut weights = HashMap::new();
    weights.insert(
        "embeddings.tok_embeddings.weight".to_string(),
        random(&mut rng, &[VOCAB_SIZE, HIDDEN_SIZE], 0.4),
    );
    weights.insert("embeddings.norm.weight".to_string(), ones(HIDDEN_SIZE));
    weights.insert("embeddings.norm.bias".to_string(), zeros(HIDDEN_SIZE));
    for layer in 0..LAYER_COUNT {
        let prefix = format!("layers.{layer}");
        weights.insert(
            format!("{prefix}.attn.Wqkv.weight"),
            random(&mut rng, &[HIDDEN_SIZE * 3, HIDDEN_SIZE], 0.5),
        );
        weights.insert(
            format!("{prefix}.attn.Wo.weight"),
            random(&mut rng, &[HIDDEN_SIZE, HIDDEN_SIZE], 0.5),
        );
        // Layer 0 of ModernBERT ships no `attn_norm`; omitting it pins that optional-loader branch.
        if layer > 0 {
            weights.insert(format!("{prefix}.attn_norm.weight"), ones(HIDDEN_SIZE));
            weights.insert(format!("{prefix}.attn_norm.bias"), zeros(HIDDEN_SIZE));
        }
        weights.insert(
            format!("{prefix}.mlp.Wi.weight"),
            random(&mut rng, &[INTERMEDIATE_SIZE * 2, HIDDEN_SIZE], 0.5),
        );
        weights.insert(
            format!("{prefix}.mlp.Wo.weight"),
            random(&mut rng, &[HIDDEN_SIZE, INTERMEDIATE_SIZE], 0.5),
        );
        weights.insert(format!("{prefix}.mlp_norm.weight"), ones(HIDDEN_SIZE));
        weights.insert(format!("{prefix}.mlp_norm.bias"), zeros(HIDDEN_SIZE));
    }
    weights.insert("final_norm.weight".to_string(), ones(HIDDEN_SIZE));
    weights.insert("final_norm.bias".to_string(), zeros(HIDDEN_SIZE));
    weights
}

static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);

/// Two registry roots (`f16/`, `int8/`), each with `index.json` and `python/` + `rust/`
/// checkpoint directories. Removed on drop.
struct Fixture {
    root: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        // A PID-only name would collide between the parallel tests of this binary.
        let sequence = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("eg-judge-e2e-{}-{sequence}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("create fixture root");
        let weights = synthetic_weights();
        for (arm, quant) in [("f16", Quant::F16), ("int8", Quant::Int8)] {
            write_registry(&root.join(arm), &weights, quant);
        }
        Self { root }
    }

    fn arm(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn write_registry(root: &Path, weights: &HashMap<String, Tensor>, quant: Quant) {
    std::fs::create_dir_all(root).expect("create registry root");
    std::fs::write(root.join("index.json"), INDEX).expect("write index.json");
    for language in ["python", "rust"] {
        let dir = root.join(language);
        std::fs::create_dir_all(dir.join("encoder")).expect("create encoder dir");
        std::fs::create_dir_all(dir.join("tokenizer")).expect("create tokenizer dir");
        std::fs::write(dir.join("encoder").join("config.json"), ENCODER_CONFIG)
            .expect("write encoder config");
        std::fs::write(dir.join("lazy.json"), LAZY_META).expect("write lazy.json");
        std::fs::write(dir.join("tokenizer").join("tokenizer.json"), TOKENIZER)
            .expect("write tokenizer.json");
        std::fs::write(
            dir.join("tokenizer").join("tokenizer_config.json"),
            TOKENIZER_CONFIG,
        )
        .expect("write tokenizer_config.json");
        candle_core::safetensors::save(&quant.store(weights), dir.join("model.safetensors"))
            .expect("write model.safetensors");
    }
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_eg-judge")
}

fn command(model: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(binary());
    command
        .arg("--model")
        .arg(model)
        .args(["--device", "cpu", "--dtype", "f16"])
        .env_remove("EG_ENGRAM_LANGUAGE")
        .args(args);
    command
}

fn run(model: &Path, args: &[&str]) -> Output {
    command(model, args).output().expect("spawn eg-judge")
}

fn run_stdin(model: &Path, args: &[&str], stdin: &[u8]) -> Output {
    let mut child = command(model, args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn eg-judge");
    child
        .stdin
        .take()
        .expect("child stdin")
        .write_all(stdin)
        .expect("write child stdin");
    child.wait_with_output().expect("wait for eg-judge")
}

/// Assert a clean exit and parse every non-empty stdout line as one JSON verdict.
fn verdicts(output: Output) -> Vec<Value> {
    assert!(
        output.status.success(),
        "exit {:?}: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).expect("stdout is utf-8");
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            serde_json::from_str(line).unwrap_or_else(|err| panic!("not JSON: {line}: {err}"))
        })
        .collect()
}

fn embedding(verdict: &Value) -> Vec<f32> {
    verdict["embedding"]
        .as_array()
        .expect("embedding array")
        .iter()
        .map(|value| value.as_f64().expect("embedding number") as f32)
        .collect()
}

fn assert_normalised(verdict: &Value) {
    assert_eq!(
        verdict["dim"].as_u64(),
        Some(HIDDEN_SIZE as u64),
        "{verdict}"
    );
    let vector = embedding(verdict);
    assert_eq!(vector.len(), HIDDEN_SIZE, "embedding size {vector:?}");
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "l2 norm {norm} for {vector:?}");
}

fn cosine(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len(), "embedding dimensions differ");
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

#[test]
fn similarity_reports_decision_for_one_pair_and_a_batch() {
    let fixture = Fixture::new();
    let model = fixture.arm("f16");

    let single = verdicts(run(
        &model,
        &[
            "similarity",
            "--text-a",
            "fn alpha beta",
            "--text-b",
            "fn alpha beta",
        ],
    ));
    assert_eq!(single.len(), 1, "{single:?}");
    assert_eq!(single[0]["decision"], "duplicate", "{}", single[0]);
    let score = single[0]["similarity"].as_f64().expect("similarity number");
    assert!((-1.0..=1.0).contains(&score), "similarity {score}");

    let batch = run_stdin(
        &model,
        &["similarity", "--stdin"],
        b"{\"text_a\":\"fn alpha\",\"text_b\":\"fn beta\"}\n{\"text_a\":\"let x\",\"text_b\":\"let y\"}\n",
    );
    let lines = verdicts(batch);
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_eq!(lines[0]["decision"], "distinct", "{}", lines[0]);
    for (index, line) in lines.iter().enumerate() {
        let score = line["similarity"].as_f64().expect("similarity number");
        assert!((-1.0..=1.0).contains(&score), "{line}");
        assert_eq!(line["index"].as_u64(), Some(index as u64), "{line}");
    }
}

#[test]
fn embed_is_dim_eight_and_l2_normalised() {
    let fixture = Fixture::new();
    let model = fixture.arm("int8");

    let single = verdicts(run(&model, &["embed", "--text", TEXT]));
    assert_eq!(single.len(), 1, "{single:?}");
    assert_normalised(&single[0]);
    assert_eq!(single[0]["checkpoint"], "synthetic-2l", "{}", single[0]);

    let batch = run_stdin(
        &model,
        &["embed", "--stdin"],
        b"{\"text\":\"fn alpha\"}\n{\"text\":\"let x\"}\n",
    );
    let lines = verdicts(batch);
    assert_eq!(lines.len(), 2, "{lines:?}");
    for (index, line) in lines.iter().enumerate() {
        assert_normalised(line);
        assert_eq!(line["index"].as_u64(), Some(index as u64), "{line}");
    }
}

#[test]
fn serve_recovers_from_bad_lines_and_exits_zero_on_eof() {
    let fixture = Fixture::new();
    let request = [
        r#"{"language":"python","text":"fn alpha beta"}"#,
        r#"{"language":"rust","text_a":"fn alpha","text_b":"fn alpha"}"#,
        r#"not-json"#,
        r#"{"language":"go","text":"fn alpha"}"#,
    ]
    .join("\n")
        + "\n";
    let lines = verdicts(run_stdin(
        &fixture.arm("f16"),
        &["serve"],
        request.as_bytes(),
    ));
    assert_eq!(lines.len(), 4, "{lines:?}");

    assert_eq!(lines[0]["language"], "python", "{}", lines[0]);
    assert_normalised(&lines[0]);

    assert_eq!(lines[1]["language"], "rust", "{}", lines[1]);
    assert!(lines[1]["decision"].is_string(), "{}", lines[1]);
    assert!(lines[1]["similarity"].is_number(), "{}", lines[1]);

    // Malformed and unknown-language lines answer `error` and leave the session usable.
    assert_eq!(lines[2]["decision"], "error", "{}", lines[2]);
    assert_eq!(lines[3]["decision"], "error", "{}", lines[3]);
    assert!(
        lines[3]["error"]
            .as_str()
            .is_some_and(|msg| msg.contains("not installed")),
        "{}",
        lines[3]
    );
}

#[test]
fn f16_and_int8_checkpoints_agree() {
    let fixture = Fixture::new();
    // Longer than the 16-token window (radius 8), so the sliding layer really masks keys.
    let long = (0..24).map(|_| TEXT).collect::<Vec<_>>().join(" ");
    let f16 = verdicts(run(&fixture.arm("f16"), &["embed", "--text", &long]));
    let int8 = verdicts(run(&fixture.arm("int8"), &["embed", "--text", &long]));
    assert_eq!((f16.len(), int8.len()), (1, 1), "{f16:?} {int8:?}");
    assert_normalised(&f16[0]);
    assert_normalised(&int8[0]);
    let agreement = cosine(&embedding(&f16[0]), &embedding(&int8[0]));
    assert!(
        agreement >= 0.99,
        "F16 vs INT8 cosine similarity {agreement}"
    );
}
#[test]
fn serve_warmup_preloads_and_then_answers() {
    let fixture = Fixture::new();
    let f16 = fixture.arm("f16");
    let stdin_v = |args, s: &str| verdicts(run_stdin(&f16, args, s.as_bytes()));
    let req = "{\"language\":\"python\",\"text\":\"fn alpha beta\"}\n{\"language\":\"rust\",\"text_a\":\"fn alpha\",\"text_b\":\"fn alpha\"}\n";
    let lines = stdin_v(&["serve", "--warmup"], req);
    assert_eq!(
        (lines.len(), &lines[0]["language"], &lines[1]["language"]),
        (2, &Value::from("python"), &Value::from("rust"))
    );
    assert_normalised(&lines[0]);
    assert!(lines[1]["similarity"].is_number());
    let long = (0..24).map(|_| TEXT).collect::<Vec<_>>().join(" ");
    let eb = stdin_v(
        &["embed", "--stdin"],
        &format!("{{\"text\":{long:?}}}\n{{\"text\":{TEXT:?}}}\n"),
    );
    assert_eq!(
        (eb[0]["truncated"].as_bool(), eb[1].get("truncated")),
        (Some(true), None)
    );
    let sb = stdin_v(
        &["similarity", "--stdin"],
        &format!("{{\"text_a\":{long:?},\"text_b\":{TEXT:?}}}\n"),
    );
    assert_eq!(sb[0]["truncated_count"], 1);
}
