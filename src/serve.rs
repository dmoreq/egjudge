//! Persistent stdio coprocess for CLI/pipe consumers: each checkpoint loads
//! once and every request line answers in place.

use std::io::Write;

use engram_judge_core::languages::Registry;
use serde::Serialize;
use serde_json::{json, Value};

use crate::batch::{read_bounded, validate_pair, validate_text, PairPayload, TextPayload};
use crate::engine::{EngineOptions, JudgeEngine};
use crate::error::{Error, Result};
use crate::run::ServeOptions;

/// Upper bound on one request line. Lines beyond it answer `error` instead of
/// growing memory without bound.
const MAX_LINE_BYTES: usize = 256 * 1024;

/// Upper bound on one `embed_batch` request in `serve` mode.
const MAX_BATCH_ITEMS: usize = 32;

/// Upper bound on one `similarity_batch` request in `serve` mode.
const MAX_BATCH_PAIRS: usize = 64;

#[derive(Debug, serde::Deserialize)]
pub struct BatchTextPayload {
    pub texts: Vec<String>,
}

#[derive(Debug, serde::Deserialize)]
pub struct BatchPairPayload {
    pub pairs: Vec<PairPayload>,
}

#[derive(Debug, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StatsOp {
    Stats,
}

#[derive(Debug, serde::Deserialize)]
pub struct StatsPayload {
    pub op: StatsOp,
}

#[derive(Debug, serde::Deserialize)]
#[serde(untagged)]
pub enum ServeRequest {
    Stats(StatsPayload),
    Similarity(PairPayload),
    SimilarityBatch(BatchPairPayload),
    Embed(TextPayload),
    EmbedBatch(BatchTextPayload),
}

#[derive(Debug, serde::Deserialize)]
pub struct ServeEnvelope {
    #[serde(default)]
    pub language: Option<String>,
    #[serde(flatten)]
    pub payload: ServeRequest,
}

#[derive(Serialize)]
struct TaggedServeVerdict<'a, T> {
    language: &'a str,
    #[serde(flatten)]
    body: &'a T,
}

/// Parse and validate one request envelope without touching the model.
pub fn parse_envelope(line: &str) -> Result<ServeEnvelope> {
    if line.is_empty() {
        return Err(Error::Input("empty request line".into()));
    }
    if line.len() > MAX_LINE_BYTES {
        return Err(Error::Input(format!(
            "request line exceeds the {MAX_LINE_BYTES}-byte cap"
        )));
    }
    let envelope: ServeEnvelope =
        serde_json::from_str(line).map_err(|e| Error::Input(format!("request line: {e}")))?;
    match &envelope.payload {
        ServeRequest::Stats(_) => {}
        ServeRequest::Similarity(pair) => validate_pair(&pair.text_a, &pair.text_b)?,
        ServeRequest::SimilarityBatch(batch) => {
            if batch.pairs.is_empty() || batch.pairs.len() > MAX_BATCH_PAIRS {
                return Err(Error::Input(format!(
                    "pairs batch must contain 1..={MAX_BATCH_PAIRS} items"
                )));
            }
            for pair in &batch.pairs {
                validate_pair(&pair.text_a, &pair.text_b)?;
            }
        }
        ServeRequest::Embed(item) => validate_text(&item.text)?,
        ServeRequest::EmbedBatch(batch) => {
            if batch.texts.is_empty() || batch.texts.len() > MAX_BATCH_ITEMS {
                return Err(Error::Input(format!(
                    "texts batch must contain 1..={MAX_BATCH_ITEMS} items"
                )));
            }
            for item in &batch.texts {
                validate_text(item)?;
            }
        }
    }
    Ok(envelope)
}

/// Parse and validate one request payload without touching the model.
pub fn parse_request(line: &str) -> Result<ServeRequest> {
    Ok(parse_envelope(line)?.payload)
}

/// Run the serve loop. Returns when stdin closes or a fatal I/O error occurs.
pub fn run(registry: Registry, options: ServeOptions) -> Result<()> {
    let default_lang = options.language.clone();
    let warmup = options.warmup;
    let mut engine = JudgeEngine::from_registry(
        registry,
        EngineOptions {
            preference: options.preference,
            dtype: options.dtype,
            max_loaded: options.max_loaded,
            recipe_threshold: options.recipe_threshold,
            max_len: options.max_len,
            veto_mode: options.veto_mode,
            cache_capacity: options.cache_capacity,
            task: options.task,
        },
    )?;
    if warmup {
        engine.warmup(default_lang.as_deref())?;
    }
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut raw = Vec::new();
    loop {
        let (read, exceeded) = read_bounded(&mut reader, Some(b'\n'), MAX_LINE_BYTES, &mut raw)?;
        if read == 0 {
            return Ok(());
        }
        let verdict = if exceeded {
            serde_json::to_string(&error_verdict(&format!(
                "request line exceeds the {MAX_LINE_BYTES}-byte cap"
            )))?
        } else {
            match std::str::from_utf8(&raw) {
                Ok(line) => dispatch_line(&mut engine, default_lang.as_deref(), line.trim())?,
                Err(err) => serde_json::to_string(&error_verdict(&format!(
                    "request line is not valid UTF-8: {err}"
                )))?,
            }
        };
        writeln!(out, "{verdict}")?;
        out.flush()?;
    }
}

fn dispatch_line(
    engine: &mut JudgeEngine,
    default_lang: Option<&str>,
    line: &str,
) -> Result<String> {
    let envelope = match parse_envelope(line) {
        Ok(env) => env,
        Err(err) => return Ok(serde_json::to_string(&error_verdict(&err.to_string()))?),
    };
    let language = envelope.language.as_deref().or(default_lang);
    match envelope.payload {
        ServeRequest::Stats(_) => Ok(serde_json::to_string(&engine.stats())?),
        ServeRequest::Similarity(pair) => {
            match engine.similarity(language, &pair.text_a, &pair.text_b) {
                Ok((name, verdict)) => Ok(serde_json::to_string(&TaggedServeVerdict {
                    language: &name,
                    body: &verdict,
                })?),
                Err(err) => Ok(serde_json::to_string(&error_verdict(&err.to_string()))?),
            }
        }
        ServeRequest::SimilarityBatch(batch) => {
            let refs: Vec<(&str, &str)> = batch
                .pairs
                .iter()
                .map(|p| (p.text_a.as_str(), p.text_b.as_str()))
                .collect();
            match engine.similarity_batch(language, &refs) {
                Ok((name, verdicts)) => Ok(serde_json::to_string(&json!({
                    "language": name,
                    "verdicts": verdicts,
                }))?),
                Err(err) => Ok(serde_json::to_string(&error_verdict(&err.to_string()))?),
            }
        }
        ServeRequest::Embed(item) => match engine.embed(language, &item.text) {
            Ok((name, verdict)) => Ok(serde_json::to_string(&TaggedServeVerdict {
                language: &name,
                body: &verdict,
            })?),
            Err(err) => Ok(serde_json::to_string(&error_verdict(&err.to_string()))?),
        },
        ServeRequest::EmbedBatch(batch) => {
            let refs: Vec<&str> = batch.texts.iter().map(String::as_str).collect();
            match engine.embed_batch(language, &refs) {
                Ok((name, embeddings)) => Ok(serde_json::to_string(&json!({
                    "language": name,
                    "embeddings": embeddings,
                }))?),
                Err(err) => Ok(serde_json::to_string(&error_verdict(&err.to_string()))?),
            }
        }
    }
}

fn error_verdict(message: &str) -> Value {
    json!({
        "decision": "error",
        "error": message,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_line_is_rejected() {
        let err = parse_request("").unwrap_err();
        assert!(err.to_string().contains("empty request line"), "{err}");
    }

    #[test]
    fn malformed_json_names_the_problem() {
        let err = parse_request("not json").unwrap_err();
        assert!(err.to_string().contains("request line"), "{err}");
    }

    #[test]
    fn incomplete_request_is_rejected() {
        let err = parse_request("{\"text_a\":\"a\"}").unwrap_err();
        assert!(err.to_string().contains("request line"), "{err}");
    }

    #[test]
    fn blank_texts_are_rejected_like_the_one_shot_paths() {
        let err = parse_request("{\"text_a\":\" \",\"text_b\":\"b\"}").unwrap_err();
        assert!(err.to_string().contains("first text is empty"), "{err}");
        let err = parse_request("{\"text_a\":\"a\",\"text_b\":\"\"}").unwrap_err();
        assert!(err.to_string().contains("second text is empty"), "{err}");
        let err = parse_request("{\"text\":\"  \"}").unwrap_err();
        assert!(err.to_string().contains("the text is empty"), "{err}");
    }

    #[test]
    fn valid_request_parses_both_sides() {
        let request = parse_request("{\"text_a\":\"a1\",\"text_b\":\"b1\"}").unwrap();
        match request {
            ServeRequest::Similarity(pair) => {
                assert_eq!(pair.text_a, "a1");
                assert_eq!(pair.text_b, "b1");
            }
            _ => panic!("expected Similarity"),
        }
    }

    #[test]
    fn valid_similarity_batch_request_parses() {
        let request = parse_request("{\"pairs\":[{\"text_a\":\"a\",\"text_b\":\"b\"}]}").unwrap();
        match request {
            ServeRequest::SimilarityBatch(batch) => assert_eq!(batch.pairs.len(), 1),
            _ => panic!("expected SimilarityBatch"),
        }
        assert!(parse_request("{\"pairs\":[]}").is_err());
    }

    #[test]
    fn valid_embed_request_parses() {
        let request = parse_request("{\"text\":\"hello\"}").unwrap();
        match request {
            ServeRequest::Embed(item) => assert_eq!(item.text, "hello"),
            _ => panic!("expected Embed"),
        }
    }

    #[test]
    fn valid_embed_batch_request_parses() {
        let request = parse_request("{\"texts\":[\"a\",\"b\"]}").unwrap();
        match request {
            ServeRequest::EmbedBatch(batch) => assert_eq!(batch.texts, vec!["a", "b"]),
            _ => panic!("expected EmbedBatch"),
        }
        assert!(parse_request("{\"texts\":[]}").is_err());
    }

    #[test]
    fn language_field_is_read_without_disturbing_the_payload() {
        let line = "{\"language\":\"python\",\"text_a\":\"a\",\"text_b\":\"b\"}";
        let env = parse_envelope(line).unwrap();
        assert_eq!(env.language.as_deref(), Some("python"));
        assert!(matches!(env.payload, ServeRequest::Similarity(_)));
        let no_lang = parse_envelope("{\"text_a\":\"a\",\"text_b\":\"b\"}").unwrap();
        assert_eq!(no_lang.language, None);
    }

    #[test]
    fn malformed_json_is_rejected_before_encoder_load() {
        let mut engine = JudgeEngine::from_registry(
            Registry::load(std::path::Path::new("/nonexistent/checkpoint")).unwrap(),
            EngineOptions {
                preference: crate::device::DevicePreference::Cpu,
                dtype: candle_core::DType::F32,
                max_loaded: 2,
                ..EngineOptions::default()
            },
        )
        .unwrap();
        let out = dispatch_line(&mut engine, Some("rust"), "not-json").unwrap();
        assert!(out.contains("\"decision\":\"error\""), "{out}");
    }

    #[test]
    fn stats_op_returns_engine_stats_without_loading_model() {
        let mut engine = JudgeEngine::from_registry(
            Registry::load(std::path::Path::new("/nonexistent/checkpoint")).unwrap(),
            EngineOptions {
                preference: crate::device::DevicePreference::Cpu,
                dtype: candle_core::DType::F32,
                ..EngineOptions::default()
            },
        )
        .unwrap();
        let out = dispatch_line(&mut engine, None, "{\"op\":\"stats\"}").unwrap();
        assert!(out.contains("\"max_loaded\":3"), "{out}");
        assert!(out.contains("\"total_load_ms\":0.0"), "{out}");
    }
}
