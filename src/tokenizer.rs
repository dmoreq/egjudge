//! BPE tokenizer wrapper for BERT-style bi-encoder sequences.

use std::path::Path;
use std::str::FromStr;

use tokenizers::Tokenizer;

use crate::config::EncoderConfig;
use crate::error::{Error, Result};

/// Upper bound on `tokenizer.json`. The shipped checkpoints ship 2.1-3.6 MB; a larger file is a
/// corrupt or hostile asset, and the whole string is parsed into memory anyway.
const MAX_TOKENIZER_JSON: u64 = 8 * 1024 * 1024;

pub struct PromptTokenizer {
    inner: Tokenizer,
    pub cls_id: u32,
    pub sep_id: u32,
}

/// Encoded prompt token IDs plus whether truncation occurred at `max_len`.
pub struct EncodedPrompt {
    pub ids: Vec<u32>,
    pub truncated: bool,
}

impl PromptTokenizer {
    pub fn load(dir: &Path, cfg: &EncoderConfig) -> Result<Self> {
        let path = dir.join("tokenizer").join("tokenizer.json");
        // Same boundary as `tokenizer_config.json`: regular file only, capped, then parsed.
        let text = crate::batch::read_regular_capped(&path, MAX_TOKENIZER_JSON)
            .map_err(|e| Error::Model(e.to_string()))?;
        let mut inner = Tokenizer::from_str(&text)
            .map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        // A `tokenizer.json` exported by a training script can embed `truncation`/`padding`
        // blocks (e.g. `max_length: 1024`). Those silently clip inputs below `--max-len` and
        // once cost 0.06 S1 AUC on Rust, so the CLI length budget must be the only authority.
        inner.with_truncation(None)?;
        inner.with_padding(None);
        // `tokenizer_config.json` is authoritative: it maps `cls_token` to `<bos>` and
        // `sep_token` to `<eos>` on the mmBERT/Gemma tokenizer, while `encoder/config.json`
        // advertises 1/1.
        let specials = SpecialTokens::load(dir)?;
        let cls_id = specials
            .cls
            .as_deref()
            .and_then(|name| inner.token_to_id(name))
            .or_else(|| inner.token_to_id("<cls>"))
            .or_else(|| inner.token_to_id("[CLS]"))
            .or_else(|| inner.token_to_id("<bos>"))
            .or(cfg.cls_token_id)
            .unwrap_or(1);
        let sep_id = specials
            .sep
            .as_deref()
            .and_then(|name| inner.token_to_id(name))
            .or_else(|| inner.token_to_id("<sep>"))
            .or_else(|| inner.token_to_id("[SEP]"))
            .or_else(|| inner.token_to_id("<eos>"))
            .or(cfg.sep_token_id)
            .unwrap_or(cls_id);
        Ok(Self {
            inner,
            cls_id,
            sep_id,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self.inner.encode(text, false)?;
        Ok(encoding.get_ids().to_vec())
    }

    /// BERT-style encoding for the bi-encoder path: `[CLS] tokens [SEP]`, truncated to `max_len`.
    pub fn encode_with_specials(&self, text: &str, max_len: usize) -> Result<Vec<u32>> {
        Ok(self.encode_with_specials_tracked(text, max_len)?.ids)
    }

    /// Like `encode_with_specials`, also returning whether tokens were truncated.
    pub fn encode_with_specials_tracked(
        &self,
        text: &str,
        max_len: usize,
    ) -> Result<EncodedPrompt> {
        let mut ids = self.encode(text)?;
        let budget = max_len.saturating_sub(2).max(1);
        let mut truncated = ids.len() > budget;
        ids.truncate(budget);
        let mut out = Vec::with_capacity(ids.len() + 2);
        out.push(self.cls_id);
        out.extend(ids);
        out.push(self.sep_id);
        if out.len() > max_len {
            out.truncate(max_len);
            truncated = true;
        }
        Ok(EncodedPrompt {
            ids: out,
            truncated,
        })
    }
}

/// The special-token names declared by `tokenizer/tokenizer_config.json`.
struct SpecialTokens {
    cls: Option<String>,
    sep: Option<String>,
}

impl SpecialTokens {
    fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer").join("tokenizer_config.json");
        // Only a missing file is optional. Anything else (a broken symlink, a directory, an
        // oversized file) is a corrupt checkpoint and must fail loudly instead of falling back
        // to `encoder/config.json` ids.
        let text = match std::fs::symlink_metadata(&path) {
            Ok(_) => crate::batch::read_regular_capped(&path, 256 * 1024)
                .map_err(|e| Error::Model(e.to_string()))?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self {
                    cls: None,
                    sep: None,
                })
            }
            Err(err) => return Err(Error::Model(format!("{}: {err}", path.display()))),
        };
        let value: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        Ok(Self {
            cls: field(&value, "cls_token"),
            sep: field(&value, "sep_token"),
        })
    }
}

fn field(value: &serde_json::Value, key: &str) -> Option<String> {
    let entry = value.get(key)?;
    if let Some(text) = entry.as_str() {
        return Some(text.to_string());
    }
    entry
        .get("content")
        .and_then(|content| content.as_str())
        .map(str::to_string)
}
