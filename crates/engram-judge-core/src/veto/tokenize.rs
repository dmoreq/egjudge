//! O(n) lexical tokenizer and alpha-normalizer for deterministic behavioral vetoing.

use std::collections::HashMap;

const STRUCTURAL: [char; 9] = ['(', ')', '[', ']', '{', '}', ',', ';', ':'];
const MULTI_OP: &[&str] = &[
    "===", "!==", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>", "//", "**", "->", "=>",
];
pub(super) const OPS: &[&str] = &[
    "===", "!==", "==", "!=", "<", "<=", ">", ">=", "&&", "||", "and", "or", "is", "in", "+", "-",
    "*", "/", "//", "**", "%", "&", "|", "^", "~", "<<", ">>",
];
pub(super) const KEYWORDS: &[&str] = &[
    "and",
    "as",
    "assert",
    "async",
    "await",
    "break",
    "case",
    "catch",
    "class",
    "const",
    "continue",
    "crate",
    "def",
    "default",
    "del",
    "dyn",
    "elif",
    "else",
    "enum",
    "except",
    "export",
    "extern",
    "false",
    "False",
    "finally",
    "fn",
    "for",
    "from",
    "function",
    "global",
    "if",
    "impl",
    "import",
    "in",
    "is",
    "lambda",
    "let",
    "loop",
    "match",
    "mod",
    "move",
    "mut",
    "nonlocal",
    "None",
    "not",
    "null",
    "or",
    "pass",
    "pub",
    "raise",
    "ref",
    "return",
    "self",
    "Self",
    "static",
    "struct",
    "super",
    "switch",
    "throw",
    "trait",
    "true",
    "True",
    "try",
    "type",
    "undefined",
    "unsafe",
    "use",
    "var",
    "where",
    "while",
    "with",
    "yield",
];

/// Tokenize and alpha-normalize a snippet for single-site veto comparison.
pub fn normalize_snippet(text: &str, lang: &str) -> Vec<String> {
    normalize(tokenize(text, lang))
}

/// A `'` that opens a character literal, not a Rust lifetime.
fn char_literal(chars: &[char], start: usize) -> bool {
    let mut i = start + 1;
    if chars.get(i) == Some(&'\\') {
        i += 1;
    }
    chars.get(i + 1) == Some(&'\'')
}

fn is_unary_minus(chars: &[char], idx: usize, prev_tok: Option<&str>) -> bool {
    let mut j = idx;
    while j > 0 && chars[j - 1].is_whitespace() {
        j -= 1;
    }
    if j == 0 {
        return true;
    }
    let prev_c = chars[j - 1];
    if matches!(
        prev_c,
        '(' | '['
            | '{'
            | ','
            | ';'
            | ':'
            | '='
            | '+'
            | '-'
            | '*'
            | '/'
            | '%'
            | '<'
            | '>'
            | '&'
            | '|'
            | '^'
            | '!'
            | '~'
    ) {
        return true;
    }
    prev_tok.is_some_and(|t| KEYWORDS.contains(&t) || OPS.contains(&t))
}

fn skip_comment(chars: &[char], i: usize, is_python: bool) -> Option<usize> {
    let c = chars[i];
    let next = chars.get(i + 1).copied();
    if is_python && c == '#' {
        let mut j = i;
        while j < chars.len() && chars[j] != '\n' {
            j += 1;
        }
        return Some(j);
    }
    if !is_python && c == '/' && next == Some('/') {
        let mut j = i;
        while j < chars.len() && chars[j] != '\n' {
            j += 1;
        }
        return Some(j);
    }
    if !is_python && c == '/' && next == Some('*') {
        let mut j = i + 2;
        while j + 1 < chars.len() && !(chars[j] == '*' && chars[j + 1] == '/') {
            j += 1;
        }
        return Some((j + 2).min(chars.len()));
    }
    None
}

fn scan_triple_quoted(chars: &[char], i: usize) -> Option<(String, usize)> {
    let c = chars[i];
    if (c != '"' && c != '\'') || chars.get(i..i + 3) != Some(&[c, c, c]) {
        return None;
    }
    let start = i + 3;
    let mut j = start;
    let mut end = chars.len();
    while j < chars.len() {
        if chars[j] == '\\' {
            j += 2;
            continue;
        }
        if chars.get(j..j + 3) == Some(&[c, c, c]) {
            end = j;
            j += 3;
            break;
        }
        j += 1;
    }
    let inner: String = chars[start..end.min(chars.len())].iter().collect();
    Some((format!("\"{inner}\""), j))
}

fn scan_rust_raw_string(chars: &[char], i: usize) -> Option<(String, usize)> {
    if chars[i] != 'r' || !matches!(chars.get(i + 1), Some('"') | Some('#')) {
        return None;
    }
    let mut h = 0;
    while chars.get(i + 1 + h) == Some(&'#') {
        h += 1;
    }
    if chars.get(i + 1 + h) != Some(&'"') {
        return None;
    }
    let start = i + 2 + h;
    let mut j = start;
    while j < chars.len() {
        if chars[j] == '"' && (0..h).all(|k| chars.get(j + 1 + k) == Some(&'#')) {
            break;
        }
        j += 1;
    }
    let inner: String = chars[start..j.min(chars.len())].iter().collect();
    let next_i = if j < chars.len() {
        j + 1 + h
    } else {
        chars.len()
    };
    Some((format!("\"{inner}\""), next_i))
}

fn scan_quoted(chars: &[char], start: usize) -> (String, usize) {
    let quote = chars[start];
    let mut i = start + 1;
    while i < chars.len() {
        if chars[i] == '\\' {
            i += 2;
            continue;
        }
        if chars[i] == quote {
            i += 1;
            break;
        }
        i += 1;
    }
    let end = i.min(chars.len());
    let inner = if end > start + 1 && chars[end - 1] == quote {
        &chars[start + 1..end - 1]
    } else {
        &chars[start..end]
    };
    let inner: String = inner.iter().collect();
    (format!("\"{inner}\""), i)
}

fn scan_number(chars: &[char], start: usize) -> (String, usize) {
    let mut i = if chars[start] == '-' {
        start + 1
    } else {
        start
    };
    while i < chars.len()
        && (chars[i].is_ascii_alphanumeric() || chars[i] == '.' || chars[i] == '_')
    {
        i += 1;
    }
    (chars[start..i].iter().collect(), i)
}

fn scan_ident(chars: &[char], start: usize) -> (String, usize) {
    let mut i = start;
    while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
        i += 1;
    }
    (chars[start..i].iter().collect(), i)
}

fn python_string_prefix_len(chars: &[char], i: usize) -> Option<(usize, bool)> {
    let c0 = chars[i].to_ascii_lowercase();
    let c1 = chars.get(i + 1).map(|c| c.to_ascii_lowercase());
    let c2 = chars.get(i + 2).copied();
    if matches!(c0, 'f' | 'r' | 'b' | 'u') && matches!(c1, Some('"') | Some('\'')) {
        return Some((1, c0 == 'f'));
    }
    if let Some(c1) = c1 {
        let two = [c0, c1];
        if matches!(two, ['f', 'r'] | ['r', 'f'] | ['b', 'r'] | ['r', 'b'])
            && matches!(c2, Some('"') | Some('\''))
        {
            return Some((2, c0 == 'f' || c1 == 'f'));
        }
    }
    None
}

fn push_string_token(out: &mut Vec<String>, tok: String, is_python: bool) {
    if is_python {
        if let Some(prev) = out.last_mut() {
            if prev.starts_with('"')
                && prev.ends_with('"')
                && prev.len() >= 2
                && tok.starts_with('"')
                && tok.ends_with('"')
                && tok.len() >= 2
            {
                let prev_inner = &prev[1..prev.len() - 1];
                let next_inner = &tok[1..tok.len() - 1];
                *prev = format!("\"{prev_inner}{next_inner}\"");
                return;
            }
        }
    }
    out.push(tok);
}

fn emit_fstring_tokens(inner: &str, out: &mut Vec<String>) {
    let chars: Vec<char> = inner.chars().collect();
    let mut lit = String::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '{' {
            if chars.get(i + 1) == Some(&'{') {
                lit.push('{');
                i += 2;
                continue;
            }
            push_string_token(out, format!("\"{lit}\""), true);
            lit.clear();
            let start = i + 1;
            let mut depth = 1usize;
            i = start;
            while i < chars.len() && depth > 0 {
                if chars[i] == '{' {
                    depth += 1;
                } else if chars[i] == '}' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                i += 1;
            }
            let expr: String = chars[start..i.min(chars.len())].iter().collect();
            let expr_main = expr.split(['!', ':']).next().unwrap_or(&expr);
            for tok in tokenize(expr_main, "python") {
                out.push(tok);
            }
            if i < chars.len() && chars[i] == '}' {
                i += 1;
            }
        } else if chars[i] == '}' && chars.get(i + 1) == Some(&'}') {
            lit.push('}');
            i += 2;
        } else {
            lit.push(chars[i]);
            i += 1;
        }
    }
    if !lit.is_empty() || out.last().is_none_or(|t| !t.starts_with('"')) {
        push_string_token(out, format!("\"{lit}\""), true);
    }
}

/// One O(n) pass: skip comments, keep string literals whole, emit semantic tokens.
pub(super) fn tokenize(text: &str, lang: &str) -> Vec<String> {
    let (is_python, is_rust) = (lang == "python", lang == "rust");
    let is_ts = !is_python && !is_rust;
    let chars: Vec<char> = text.chars().collect();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if let Some(next_i) = skip_comment(&chars, i, is_python) {
            i = next_i;
        } else if let Some((plen, is_f)) = is_python
            .then(|| python_string_prefix_len(&chars, i))
            .flatten()
        {
            let q_idx = i + plen;
            let (tok, next_i) =
                scan_triple_quoted(&chars, q_idx).unwrap_or_else(|| scan_quoted(&chars, q_idx));
            if is_f && tok.len() >= 2 {
                let trim =
                    if tok.len() >= 6 && (tok.starts_with("\"\"\"") || tok.starts_with("'''")) {
                        3
                    } else {
                        1
                    };
                emit_fstring_tokens(&tok[trim..tok.len() - trim], &mut out);
            } else {
                push_string_token(&mut out, tok, true);
            }
            i = next_i;
        } else if let Some((tok, next_i)) = is_python
            .then(|| scan_triple_quoted(&chars, i))
            .flatten()
            .or_else(|| is_rust.then(|| scan_rust_raw_string(&chars, i)).flatten())
        {
            push_string_token(&mut out, tok, is_python);
            i = next_i;
        } else if c == '"'
            || (c == '\'' && (!is_rust || char_literal(&chars, i)))
            || (is_ts && c == '`')
        {
            let (tok, next_i) = scan_quoted(&chars, i);
            push_string_token(&mut out, tok, is_python);
            i = next_i;
        } else if c.is_ascii_digit()
            || (c == '-'
                && chars.get(i + 1).is_some_and(|n| n.is_ascii_digit())
                && is_unary_minus(&chars, i, out.last().map(String::as_str)))
        {
            let (tok, next_i) = scan_number(&chars, i);
            out.push(tok);
            i = next_i;
        } else if c.is_ascii_alphabetic() || c == '_' {
            let (tok, next_i) = scan_ident(&chars, i);
            out.push(tok);
            i = next_i;
        } else if let Some(op) = chars
            .get(i..i + 3)
            .or_else(|| chars.get(i..i + 2))
            .map(String::from_iter)
            .filter(|p| MULTI_OP.contains(&p.as_str()))
            .or_else(|| {
                chars
                    .get(i..i + 2)
                    .map(String::from_iter)
                    .filter(|p| MULTI_OP.contains(&p.as_str()))
            })
        {
            i += op.chars().count();
            out.push(op);
        } else {
            if !STRUCTURAL.contains(&c) {
                out.push(c.to_string());
            }
            i += 1;
        }
    }
    out
}

/// Alpha-normalise non-keyword identifiers so a pure rename collapses to one stream.
fn normalize(tokens: Vec<String>) -> Vec<String> {
    let mut aliases: HashMap<String, String> = HashMap::new();
    let mut out = Vec::with_capacity(tokens.len());
    for token in tokens {
        let ident = token
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
        if ident && !KEYWORDS.contains(&token.as_str()) {
            let next = aliases.len();
            let alias = aliases.entry(token).or_insert_with(|| format!("v{next}"));
            out.push(alias.clone());
        } else {
            out.push(token);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::normalize_snippet;

    #[test]
    fn python_fstring_inner_expressions_emit_tokens() {
        let a = normalize_snippet("return f\"val={x + 1}\"", "python");
        let b = normalize_snippet("return f\"val={x - 1}\"", "python");
        assert_ne!(a, b);
        let c = normalize_snippet("return f\"\"\"val={x + 1}\"\"\"", "python");
        let d = normalize_snippet("return f\"\"\"val={x - 1}\"\"\"", "python");
        assert_ne!(c, d);
    }
}
