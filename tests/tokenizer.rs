//! Tokenizer loader contract: CLI length budget wins over baked-in tokenizer settings.

use std::path::Path;

use engram_judge::config::EncoderConfig;
use engram_judge::tokenizer::PromptTokenizer;
use engram_judge::Error;

mod tests {
    use super::*;

    const WORDS: [&str; 10] = ["w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9"];
    const PADDING: &str = r#""padding":{"strategy":{"Fixed":32},"direction":"Right","pad_to_multiple_of":null,"pad_id":0,"pad_type_id":0,"pad_token":"[UNK]"}"#;

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("eg-judge-tok-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("tokenizer")).unwrap();
        dir
    }

    fn config() -> EncoderConfig {
        serde_json::from_str(
            r#"{"vocab_size":16,"hidden_size":8,"num_hidden_layers":2,
                "num_attention_heads":2,"intermediate_size":16,
                "global_attn_every_n_layers":2,"cls_token_id":11,"sep_token_id":12}"#,
        )
        .unwrap()
    }

    /// Write a WordLevel `tokenizer.json`; `extra` is spliced in verbatim so a test can embed
    /// the `truncation`/`padding` blocks a training export may carry.
    fn write_tokenizer_with(dir: &Path, extra: &str) {
        let mut entries = vec![r#""[UNK]":0"#.to_string()];
        for (i, word) in WORDS.iter().enumerate() {
            entries.push(format!(r#""{word}":{}"#, i + 1));
        }
        entries.push(r#""[CLS]":11"#.to_string());
        entries.push(r#""[SEP]":12"#.to_string());
        let json = format!(
            r#"{{"version":"1.0",{extra}"added_tokens":[],"post_processor":null,"decoder":null,"normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"[UNK]"}}}}"#,
            entries.join(",")
        );
        std::fs::write(dir.join("tokenizer").join("tokenizer.json"), json).unwrap();
    }

    fn truncation(max: usize) -> String {
        format!(
            r#""truncation":{{"max_length":{max},"strategy":"LongestFirst","stride":0,"direction":"Right"}},"#
        )
    }

    #[test]
    fn load_clears_embedded_truncation() {
        let dir = tmp_dir("trunc");
        write_tokenizer_with(&dir, &truncation(4));
        let tok = PromptTokenizer::load(&dir, &config()).unwrap();
        let ids = tok.encode_with_specials(&WORDS.join(" "), 16).unwrap();
        assert_eq!(ids.len(), 12, "{ids:?}");
        assert_eq!(ids[0], 11);
        assert_eq!(&ids[1..11], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10][..]);
        assert_eq!(ids[11], 12);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_clears_embedded_padding() {
        let dir = tmp_dir("pad");
        // Unpatched, `encode` pads every input to 32 ids and the sequence becomes 16 after
        // truncation; cleared, it stays 12.
        write_tokenizer_with(&dir, &format!("{PADDING},"));
        let tok = PromptTokenizer::load(&dir, &config()).unwrap();
        let ids = tok.encode_with_specials(&WORDS.join(" "), 16).unwrap();
        assert_eq!(ids.len(), 12, "{ids:?}");
        assert_eq!(&ids[1..11], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10][..]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_rejects_oversized_tokenizer_config() {
        let dir = tmp_dir("oversize");
        write_tokenizer_with(&dir, "");
        let mut body = String::from(r#"{"cls_token":"<cls>""#);
        while body.len() <= 256 * 1024 {
            body.push(' ');
        }
        std::fs::write(dir.join("tokenizer").join("tokenizer_config.json"), body).unwrap();
        let err = PromptTokenizer::load(&dir, &config())
            .err()
            .expect("oversized config must fail");
        assert!(matches!(err, Error::Model(_)), "{err}");
        assert!(err.to_string().contains("exceeds"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn load_rejects_symlinked_tokenizer_config() {
        let dir = tmp_dir("symlink");
        write_tokenizer_with(&dir, "");
        let target = dir.join("outside_config.json");
        std::fs::write(&target, r#"{"cls_token":"<cls>"}"#).unwrap();
        let link = dir.join("tokenizer").join("tokenizer_config.json");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let err = PromptTokenizer::load(&dir, &config())
            .err()
            .expect("symlinked config must fail");
        assert!(matches!(err, Error::Model(_)), "{err}");
        assert!(err.to_string().contains("regular file"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn load_rejects_broken_symlink_tokenizer_config() {
        let dir = tmp_dir("broken");
        write_tokenizer_with(&dir, "");
        let link = dir.join("tokenizer").join("tokenizer_config.json");
        std::os::unix::fs::symlink(dir.join("missing.json"), &link).unwrap();
        let err = PromptTokenizer::load(&dir, &config())
            .err()
            .expect("broken symlink must fail loudly");
        assert!(matches!(err, Error::Model(_)), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_rejects_a_directory_or_symlinked_tokenizer_json() {
        let dir = tmp_dir("toksymlink");
        // A directory where the tokenizer belongs must not be read as a checkpoint asset.
        std::fs::create_dir_all(dir.join("tokenizer").join("tokenizer.json")).unwrap();
        let err = PromptTokenizer::load(&dir, &config())
            .err()
            .expect("directory tokenizer must fail");
        assert!(matches!(err, Error::Model(_)), "{err}");
        assert!(err.to_string().contains("regular file"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);

        #[cfg(unix)]
        {
            let dir = tmp_dir("toksymlink2");
            let real = dir.join("real_tokenizer.json");
            std::fs::write(&real, "{}").unwrap();
            std::os::unix::fs::symlink(&real, dir.join("tokenizer").join("tokenizer.json"))
                .unwrap();
            let err = PromptTokenizer::load(&dir, &config())
                .err()
                .expect("symlinked tokenizer must fail");
            assert!(err.to_string().contains("regular file"), "{err}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
