//! Integration tests for `JudgeEngine`: task prefixes, similarity_batch,
//! score_precomputed, and idle encoder reaping on a synthetic INT8 checkpoint.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use candle_core::{DType, Device, Tensor};
use engram_judge::{EmbedTask, EngineOptions, JudgeEngine};

const VOCAB_SIZE: usize = 16;
const HIDDEN_SIZE: usize = 8;
const INTERMEDIATE_SIZE: usize = 16;
const LAYER_COUNT: usize = 2;
const SEED: u64 = 0x5eed_0000_0000_0002;

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "engram-judge-engine-test-{label}-{}-{id}",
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

struct Lcg(u64);
impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as u32) as f32 / 16_777_216.0
    }
}

fn fill(rng: &mut Lcg, shape: &[usize], scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|_| (rng.unit() - 0.5) * 2.0 * scale).collect();
    Tensor::from_vec(data, shape, &Device::Cpu).unwrap()
}

fn build_synthetic_checkpoint(dir: &Path) {
    let mut rng = Lcg(SEED);
    let mut weights = HashMap::new();
    weights.insert(
        "embeddings.tok_embeddings.weight".to_string(),
        fill(&mut rng, &[VOCAB_SIZE, HIDDEN_SIZE], 0.5),
    );
    weights.insert(
        "embeddings.norm.weight".to_string(),
        Tensor::ones((HIDDEN_SIZE,), DType::F32, &Device::Cpu).unwrap(),
    );
    for layer in 0..LAYER_COUNT {
        let p = format!("layers.{layer}");
        if layer > 0 {
            weights.insert(
                format!("{p}.attn_norm.weight"),
                Tensor::ones((HIDDEN_SIZE,), DType::F32, &Device::Cpu).unwrap(),
            );
        }
        weights.insert(
            format!("{p}.attn.Wqkv.weight"),
            fill(&mut rng, &[3 * HIDDEN_SIZE, HIDDEN_SIZE], 0.25),
        );
        weights.insert(
            format!("{p}.attn.Wo.weight"),
            fill(&mut rng, &[HIDDEN_SIZE, HIDDEN_SIZE], 0.25),
        );
        weights.insert(
            format!("{p}.mlp_norm.weight"),
            Tensor::ones((HIDDEN_SIZE,), DType::F32, &Device::Cpu).unwrap(),
        );
        weights.insert(
            format!("{p}.mlp.Wi.weight"),
            fill(&mut rng, &[2 * INTERMEDIATE_SIZE, HIDDEN_SIZE], 0.25),
        );
        weights.insert(
            format!("{p}.mlp.Wo.weight"),
            fill(&mut rng, &[HIDDEN_SIZE, INTERMEDIATE_SIZE], 0.25),
        );
    }
    weights.insert(
        "final_norm.weight".to_string(),
        Tensor::ones((HIDDEN_SIZE,), DType::F32, &Device::Cpu).unwrap(),
    );

    let mut int8 = HashMap::new();
    for (name, tensor) in weights {
        if tensor.dims().len() == 2 {
            let (rows, cols) = tensor.dims2().unwrap();
            let flat = tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let mut q8 = Vec::with_capacity(rows * cols);
            let mut scales = Vec::with_capacity(rows);
            for r in 0..rows {
                let row = &flat[r * cols..(r + 1) * cols];
                let max_abs = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
                scales.push(scale);
                for &v in row {
                    q8.push(((v / scale).round().clamp(-127.0, 127.0) as i8) as u8);
                }
            }
            int8.insert(
                format!("{name}.q8"),
                Tensor::from_vec(q8, (rows, cols), &Device::Cpu).unwrap(),
            );
            int8.insert(
                format!("{name}.scale"),
                Tensor::from_vec(scales, (rows,), &Device::Cpu).unwrap(),
            );
        } else {
            int8.insert(name, tensor.to_dtype(DType::F16).unwrap());
        }
    }

    let py = dir.join("python");
    fs::create_dir_all(py.join("encoder")).unwrap();
    fs::create_dir_all(py.join("tokenizer")).unwrap();
    candle_core::safetensors::save(&int8, py.join("model.safetensors")).unwrap();
    fs::write(
        py.join("encoder/config.json"),
        r#"{"vocab_size":16,"hidden_size":8,"num_hidden_layers":2,"num_attention_heads":2,"intermediate_size":16,"global_attn_every_n_layers":2,"local_attention":16,"layer_norm_eps":1e-5,"cls_token_id":1,"sep_token_id":2,"layer_types":["full_attention","sliding_attention"]}"#,
    ).unwrap();
    fs::write(
        py.join("lazy.json"),
        r#"{"checkpoint":"synthetic-v4","weight_prefix":"","pooling":"mean","task_prefixes":{"code":"code ","query":"query ","memory":"memory "},"matryoshka_dims":[4,8]}"#,
    ).unwrap();
    fs::write(
        py.join("tokenizer/tokenizer.json"),
        r#"{"version":"1.0","added_tokens":[{"id":0,"content":"[UNK]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":1,"content":"[CLS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":2,"content":"[SEP]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"[CLS]":1,"[SEP]":2,"fn":3,"let":4,"for":5,"in":6,"alpha":7,"beta":8,"code":9,"query":10,"memory":11,"sum":12,"x":13,"y":14,"return":15},"unk_token":"[UNK]"}}"#,
    ).unwrap();
    fs::write(
        py.join("tokenizer/tokenizer_config.json"),
        r#"{"cls_token":"[CLS]","sep_token":"[SEP]"}"#,
    )
    .unwrap();
    fs::write(
        dir.join("index.json"),
        r#"{"schema":1,"default":"python","languages":{"python":{"dir":"python","checkpoint":"synthetic-v4","threshold":0.5,"max_len":64}}}"#,
    ).unwrap();
}

#[test]
fn judge_engine_supports_task_prefixes_batch_and_precomputed_scoring() {
    let dir = TempDir::new("engine");
    build_synthetic_checkpoint(dir.path());

    let mut engine = JudgeEngine::load(
        dir.path(),
        EngineOptions {
            preference: engram_judge::device::DevicePreference::Cpu,
            dtype: DType::F32,
            ..EngineOptions::default()
        },
    )
    .unwrap();

    let v_code = engine
        .embed_with_task(Some("python"), EmbedTask::Code, "fn alpha beta sum")
        .unwrap();
    let v_query = engine
        .embed_with_task(Some("python"), EmbedTask::Query, "fn alpha beta sum")
        .unwrap();
    assert_eq!(v_code.len(), HIDDEN_SIZE);
    assert_ne!(v_code, v_query, "task prefixes must differentiate vectors");

    let batch = engine
        .embed_batch_with_task(Some("python"), EmbedTask::Memory, &["fn alpha", "let x"])
        .unwrap();
    assert_eq!(batch.len(), 2);

    let (_, verdicts) = engine
        .similarity_batch(
            Some("python"),
            &[
                ("def f(x): return x + 1", "def f(x): return x - 1"),
                ("fn alpha beta sum", "fn alpha beta sum"),
            ],
        )
        .unwrap();
    assert!(verdicts[0].vetoed);
    assert_eq!(verdicts[0].decision, "distinct");
    assert_eq!(verdicts[0].similarity, 0.0);
    assert!(!verdicts[1].vetoed);
    assert_eq!(verdicts[1].decision, "duplicate");

    let (_, pre) = engine
        .score_precomputed(
            Some("python"),
            0.99,
            "def f(x): return x + 1",
            "def f(x): return x - 1",
        )
        .unwrap();
    assert!(pre.vetoed);
    assert_eq!(pre.device, "precomputed");
    assert_eq!(pre.decision, "distinct");

    let (_, pre_dup) = engine
        .score_precomputed(
            Some("python"),
            0.95,
            "fn total(xs: &[u32]) -> u32 {\n    let mut acc = 0;\n    for x in xs { acc += *x; }\n    acc\n}",
            "fn sum_all(values: &[u32]) -> u32 {\n    let mut total = 0;\n    for value in values { total += *value; }\n    total\n}",
        )
        .unwrap();
    assert!(!pre_dup.vetoed);
    assert_eq!(pre_dup.decision, "duplicate");

    assert!(engine
        .score_precomputed(Some("python"), f32::NAN, "fn a() {}", "fn b() {}")
        .is_err());

    engine.reap_loaded();
}
