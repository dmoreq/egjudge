//! Persistent stdio coprocess for the MCP server path: each checkpoint loads
//! once and every request line answers in place, removing the per-call
//! process spawn and Metal warm-up from multi-call sessions.
//!
//! Protocol: one NDJSON request per stdin line (`{"text_a": "...",
//! "text_b": "..."}` or `{"text": "..."}`), one NDJSON verdict line per
//! request on stdout, flushed immediately. An optional `"language"` field picks
//! the checkpoint for that line; omitted, the CLI language or the registry
//! default is used. EOF ends the session with exit 0. A malformed line answers
//! with a `decision: "error"` verdict and keeps the session alive — one bad
//! request must never kill the pipe for the callers behind it.

use std::collections::HashMap;
use std::io::Write;

use serde_json::{json, Value};

use crate::batch::{read_bounded, validate_pair, validate_text, PairPayload, TextPayload};
use crate::bi_encoder::BiEncoder;
use crate::error::{Error, Result};
use crate::languages::Registry;
use crate::run::ServeOptions;

/// Upper bound on one request line. Lines beyond it answer `error` instead of
/// growing memory without bound.
const MAX_LINE_BYTES: usize = 256 * 1024;

#[derive(Debug, serde::Deserialize)]
#[serde(untagged)]
pub enum ServeRequest {
    Similarity(PairPayload),
    Embed(TextPayload),
}

/// Parse and validate one request line without touching the model: pure
/// protocol handling, testable without a checkpoint.
pub fn parse_request(line: &str) -> Result<ServeRequest> {
    if line.is_empty() {
        return Err(Error::Input("empty request line".into()));
    }
    if line.len() > MAX_LINE_BYTES {
        return Err(Error::Input(format!(
            "request line exceeds the {MAX_LINE_BYTES}-byte cap"
        )));
    }
    let request: ServeRequest =
        serde_json::from_str(line).map_err(|e| Error::Input(format!("request line: {e}")))?;
    match &request {
        ServeRequest::Similarity(pair) => validate_pair(&pair.text_a, &pair.text_b)?,
        ServeRequest::Embed(item) => validate_text(&item.text)?,
    }
    Ok(request)
}

/// Language named on this line, if any. Parsed separately so the payload types stay minimal.
fn requested_language(line: &str) -> Option<String> {
    serde_json::from_str::<Value>(line).ok().and_then(|value| {
        value
            .get("language")
            .and_then(Value::as_str)
            .map(str::to_string)
    })
}

/// Encoders are built on first use and reused for the rest of the session.
struct Encoders {
    registry: Registry,
    options: ServeOptions,
    loaded: HashMap<String, BiEncoder>,
}

impl Encoders {
    fn get(&mut self, requested: Option<&str>) -> Result<(String, &mut BiEncoder)> {
        let language = self.registry.resolve(requested)?;
        let name = language.name.to_string();
        if !self.loaded.contains_key(&name) {
            let threshold = language
                .threshold
                .or(self.options.recipe_threshold)
                .unwrap_or(0.5);
            let max_len = self
                .options
                .max_len
                .or(language.max_len)
                .unwrap_or(crate::bi_encoder::DEFAULT_BI_MAX_LEN);
            let encoder = BiEncoder::load(
                &language.dir,
                self.options.preference,
                self.options.dtype,
                threshold,
                max_len,
            )?;
            self.loaded.insert(name.clone(), encoder);
        }
        let encoder = self.loaded.get_mut(&name).expect("just inserted");
        Ok((name, encoder))
    }
}

/// Run the serve loop. Returns when stdin closes or a fatal I/O error occurs;
/// per-request failures answer as error verdicts and never break the session.
pub fn run(registry: Registry, options: ServeOptions) -> Result<()> {
    let mut encoders = Encoders {
        registry,
        options,
        loaded: HashMap::new(),
    };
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
            error_verdict(&format!(
                "request line exceeds the {MAX_LINE_BYTES}-byte cap"
            ))
        } else {
            let line = String::from_utf8_lossy(&raw);
            dispatch_line(&mut encoders, line.trim())?
        };
        writeln!(out, "{verdict}")?;
        out.flush()?;
    }
}

fn dispatch_line(encoders: &mut Encoders, line: &str) -> Result<Value> {
    let language = requested_language(line).or_else(|| encoders.options.language.clone());
    let (name, encoder) = match encoders.get(language.as_deref()) {
        Ok(pair) => pair,
        Err(err) => return Ok(error_verdict(&err.to_string())),
    };
    let mut verdict = match parse_request(line) {
        Ok(ServeRequest::Similarity(pair)) => {
            serde_json::to_value(encoder.similarity(&pair.text_a, &pair.text_b)?)?
        }
        Ok(ServeRequest::Embed(item)) => {
            serde_json::to_value(encoder.embed_verdict(&item.text, None)?)?
        }
        Err(err) => return Ok(error_verdict(&err.to_string())),
    };
    verdict["language"] = json!(name);
    Ok(verdict)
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
            ServeRequest::Embed(_) => panic!("expected Similarity"),
        }
    }

    #[test]
    fn valid_embed_request_parses() {
        let request = parse_request("{\"text\":\"hello\"}").unwrap();
        match request {
            ServeRequest::Embed(item) => assert_eq!(item.text, "hello"),
            ServeRequest::Similarity(_) => panic!("expected Embed"),
        }
    }

    #[test]
    fn language_field_is_read_without_disturbing_the_payload() {
        let line = "{\"language\":\"python\",\"text_a\":\"a\",\"text_b\":\"b\"}";
        assert_eq!(requested_language(line).as_deref(), Some("python"));
        let request = parse_request(line).unwrap();
        assert!(matches!(request, ServeRequest::Similarity(_)));
        assert_eq!(
            requested_language("{\"text_a\":\"a\",\"text_b\":\"b\"}"),
            None
        );
    }
}
