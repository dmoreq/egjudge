//! Persistent stdio coprocess for the MCP server path: each checkpoint loads
//! once and every request line answers in place, removing the per-call
//! process spawn and Metal warm-up from multi-call sessions.
//!
//! Protocol: one NDJSON request per stdin line (`{"text_a": "...",
//! "text_b": "..."}` or `{"text": "..."}`), one NDJSON verdict line per
//! request on stdout, flushed immediately. `--max-loaded` bounds the checkpoint cache and
//! `--warmup` preloads the served language before the first line. An optional `"language"` field picks
//! the checkpoint for that line; omitted, the CLI language or the registry
//! default is used. EOF ends the session with exit 0. A malformed line answers
//! with a `decision: "error"` verdict and keeps the session alive — one bad
//! request must never kill the pipe for the callers behind it.

use std::collections::{HashMap, VecDeque};
use std::io::Write;

use serde::Serialize;
use serde_json::{json, Value};

use crate::batch::{read_bounded, validate_pair, validate_text, PairPayload, TextPayload};
use crate::bi_encoder::BiEncoder;
use crate::device::DeviceChoice;
use crate::error::{Error, Result};
use crate::languages::Registry;
use crate::run::{resolve_max_len, resolve_threshold, ServeOptions};

/// Upper bound on one request line. Lines beyond it answer `error` instead of
/// growing memory without bound.
const MAX_LINE_BYTES: usize = 256 * 1024;

/// Upper bound on one `embed_batch` request in `serve` mode.
const MAX_BATCH_ITEMS: usize = 32;

#[derive(Debug, serde::Deserialize)]
pub struct BatchTextPayload {
    pub texts: Vec<String>,
}

#[derive(Debug, serde::Deserialize)]
#[serde(untagged)]
pub enum ServeRequest {
    Similarity(PairPayload),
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

/// Parse and validate one request envelope without touching the model: pure
/// protocol handling, testable without a checkpoint.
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
        ServeRequest::Similarity(pair) => validate_pair(&pair.text_a, &pair.text_b)?,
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

/// Encoders are built on first use and reused with bounded LRU capacity.
struct Encoders {
    registry: Registry,
    options: ServeOptions,
    device: Option<DeviceChoice>,
    loaded: HashMap<String, BiEncoder>,
    lru: Lru,
}

/// Key bookkeeping for the encoder cache, split out so the eviction bound is testable without a
/// checkpoint. `load` happens before eviction, so peak residency is `max + 1`; that keeps a warm
/// encoder alive when a replacement load fails.
struct Lru {
    max: usize,
    order: VecDeque<String>,
}

impl Lru {
    fn new(max: usize) -> Self {
        Self {
            max,
            order: VecDeque::new(),
        }
    }

    /// Mark `name` as most recently used and return the key to evict, if the bound overflowed.
    fn touch(&mut self, name: &str) -> Option<String> {
        self.order.retain(|key| key != name);
        self.order.push_back(name.to_string());
        if self.order.len() > self.max {
            self.order.pop_front()
        } else {
            None
        }
    }
}

/// Insert-or-refresh `name` in the cache and drop the key the bound pushed out.
///
/// Generic over the value type so the bound and the map stays testable without a checkpoint.
fn admit<V>(loaded: &mut HashMap<String, V>, lru: &mut Lru, name: &str) {
    if let Some(evict) = lru.touch(name) {
        loaded.remove(&evict);
    }
}

impl Encoders {
    fn get(&mut self, requested: Option<&str>) -> Result<(String, &mut BiEncoder)> {
        let language = self.registry.resolve(requested)?;
        let name = language.name.to_string();
        if !self.loaded.contains_key(&name) {
            if self.device.is_none() {
                self.device = Some(DeviceChoice::select(self.options.preference)?);
            }
            let choice = self.device.as_ref().expect("just initialized");
            let threshold =
                resolve_threshold(None, language.threshold, self.options.recipe_threshold);
            let max_len = resolve_max_len(self.options.max_len, language.max_len);
            let encoder = BiEncoder::load_on_device(
                &language.dir,
                choice.device.clone(),
                choice.name,
                self.options.dtype,
                threshold,
                max_len,
            )?;
            self.loaded.insert(name.clone(), encoder);
        }
        admit(&mut self.loaded, &mut self.lru, &name);
        let encoder = self.loaded.get_mut(&name).expect("just inserted");
        Ok((name, encoder))
    }
}

/// Run the serve loop. Returns when stdin closes or a fatal I/O error occurs;
/// per-request failures answer as error verdicts and never break the session.
pub fn run(registry: Registry, options: ServeOptions) -> Result<()> {
    if options.max_loaded == 0 {
        return Err(Error::Input("--max-loaded must be at least 1".into()));
    }
    let warmup = options.warmup;
    let lru = Lru::new(options.max_loaded);
    let mut encoders = Encoders {
        registry,
        options,
        device: None,
        loaded: HashMap::new(),
        lru,
    };
    if warmup {
        // Cold Metal kernel compilation costs ~9 s on the first forward pass. Do it before the
        // first request arrives so that latency lands in startup, not in a caller's timeout.
        let language = encoders.options.language.clone();
        let (_, encoder) = encoders.get(language.as_deref())?;
        encoder.embed_verdict("warmup", None)?;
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
                Ok(line) => dispatch_line(&mut encoders, line.trim())?,
                Err(err) => serde_json::to_string(&error_verdict(&format!(
                    "request line is not valid UTF-8: {err}"
                )))?,
            }
        };
        writeln!(out, "{verdict}")?;
        out.flush()?;
    }
}

fn dispatch_line(encoders: &mut Encoders, line: &str) -> Result<String> {
    let envelope = match parse_envelope(line) {
        Ok(env) => env,
        Err(err) => return Ok(serde_json::to_string(&error_verdict(&err.to_string()))?),
    };
    let language = envelope
        .language
        .or_else(|| encoders.options.language.clone());
    let (name, encoder) = match encoders.get(language.as_deref()) {
        Ok(pair) => pair,
        Err(err) => return Ok(serde_json::to_string(&error_verdict(&err.to_string()))?),
    };
    match envelope.payload {
        ServeRequest::Similarity(pair) => match encoder.similarity(&pair.text_a, &pair.text_b) {
            Ok(verdict) => Ok(serde_json::to_string(&TaggedServeVerdict {
                language: &name,
                body: &verdict,
            })?),
            Err(err) => Ok(serde_json::to_string(&error_verdict(&err.to_string()))?),
        },
        ServeRequest::Embed(item) => match encoder.embed_verdict(&item.text, None) {
            Ok(verdict) => Ok(serde_json::to_string(&TaggedServeVerdict {
                language: &name,
                body: &verdict,
            })?),
            Err(err) => Ok(serde_json::to_string(&error_verdict(&err.to_string()))?),
        },
        ServeRequest::EmbedBatch(batch) => {
            let refs: Vec<&str> = batch.texts.iter().map(String::as_str).collect();
            match encoder.embed_batch(&refs) {
                Ok(embeddings) => Ok(serde_json::to_string(&json!({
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
            ServeRequest::Embed(_) | ServeRequest::EmbedBatch(_) => panic!("expected Similarity"),
        }
    }

    #[test]
    fn valid_embed_request_parses() {
        let request = parse_request("{\"text\":\"hello\"}").unwrap();
        match request {
            ServeRequest::Embed(item) => assert_eq!(item.text, "hello"),
            ServeRequest::Similarity(_) | ServeRequest::EmbedBatch(_) => panic!("expected Embed"),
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
    fn lru_evicts_the_least_recently_used_key() {
        let mut lru = Lru::new(2);
        assert_eq!(lru.touch("python"), None);
        assert_eq!(lru.touch("rust"), None);
        assert_eq!(lru.touch("python"), None, "a hit must not evict");
        assert_eq!(lru.touch("go"), Some("rust".to_string()));
        assert_eq!(lru.order.len(), 2);
    }

    #[test]
    fn lru_with_bound_one_never_keeps_two_keys() {
        let mut lru = Lru::new(1);
        assert_eq!(lru.touch("python"), None);
        assert_eq!(lru.touch("rust"), Some("python".to_string()));
        assert_eq!(lru.touch("python"), Some("rust".to_string()));
        assert_eq!(lru.order.len(), 1);
        assert_eq!(lru.order.front().map(String::as_str), Some("python"));
    }

    #[test]
    fn admit_drops_the_evicted_key_from_the_cache_map() {
        let mut loaded: HashMap<String, u8> = HashMap::new();
        let mut lru = Lru::new(1);
        for (key, value) in [("python", 1u8), ("rust", 2), ("python", 3)] {
            loaded.insert(key.to_string(), value);
            admit(&mut loaded, &mut lru, key);
            assert!(loaded.len() <= 1, "{key}: {loaded:?}");
        }
        assert_eq!(
            loaded.keys().map(String::as_str).collect::<Vec<_>>(),
            ["python"]
        );
        assert_eq!(loaded["python"], 3, "the refresh must keep the new value");
    }

    #[test]
    fn malformed_json_is_rejected_before_encoder_load() {
        let mut encoders = Encoders {
            registry: Registry::load(std::path::Path::new("/nonexistent/checkpoint")).unwrap(),
            options: ServeOptions {
                language: Some("rust".into()),
                preference: crate::device::DevicePreference::Cpu,
                dtype: candle_core::DType::F32,
                recipe_threshold: None,
                max_len: None,
                max_loaded: 2,
                warmup: false,
            },
            lru: Lru::new(2),
            device: None,
            loaded: HashMap::new(),
        };
        let out = dispatch_line(&mut encoders, "not-json").unwrap();
        assert!(out.contains("\"decision\":\"error\""), "{out}");
    }
}
