//! Deterministic post-cosine syntax penalty and cosine similarity helpers.

pub const DEFAULT_BI_MAX_LEN: usize = 512;
pub const MAX_BI_MAX_LEN: usize = 8192;

const LENGTH_PENALTY_TIERS: &[(usize, f32)] = &[(8, 0.72), (16, 0.88), (32, 0.96)];
const DIVERSITY_PENALTY_TIERS: &[(f32, f32)] = &[(0.55, 0.85), (0.75, 0.94)];

/// One lowercase alphanumeric word token.
pub fn word_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            current.push(c.to_ascii_lowercase());
        } else if !current.is_empty() {
            out.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Deterministic post-cosine syntax penalty in `(0.0, 1.0]`.
pub fn syntax_factor(first: &str, second: &str) -> f32 {
    let left = word_tokens(first);
    let right = word_tokens(second);
    let shorter = left.len().min(right.len());
    let len_factor = LENGTH_PENALTY_TIERS
        .iter()
        .find(|(limit, _)| shorter < *limit)
        .map_or(1.0, |(_, f)| *f);
    let diversity = |tokens: &[String]| -> f32 {
        if tokens.is_empty() {
            return 1.0;
        }
        let mut seen = tokens.to_vec();
        seen.sort();
        seen.dedup();
        seen.len() as f32 / tokens.len() as f32
    };
    let repetition = diversity(&left).min(diversity(&right));
    let div_factor = DIVERSITY_PENALTY_TIERS
        .iter()
        .find(|(limit, _)| repetition < *limit)
        .map_or(1.0, |(_, f)| *f);
    len_factor * div_factor
}

/// Cosine similarity for already L2-normalised vectors is a dot product; clamp to [-1, 1].
pub fn cosine(left: &[f32], right: &[f32]) -> f32 {
    if left.len() != right.len() {
        return 0.0;
    }
    let dot: f32 = left.iter().zip(right).map(|(a, b)| a * b).sum();
    dot.clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::{cosine, syntax_factor, word_tokens};

    #[test]
    fn cosine_of_identical_vectors_is_one() {
        let v = vec![0.6, 0.8];
        assert!((cosine(&v, &v) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_of_orthogonal_vectors_is_zero() {
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
    }

    #[test]
    fn length_mismatch_is_zero_not_a_panic() {
        assert_eq!(cosine(&[1.0], &[1.0, 2.0]), 0.0);
    }

    #[test]
    fn word_tokens_are_lowercase_alphanumeric_runs() {
        let tokens = word_tokens("fn foo_Bar() { 1 + 1 }");
        assert_eq!(tokens, vec!["fn", "foo_bar", "1", "1"]);
    }

    #[test]
    fn one_liner_pairs_are_penalised_hard() {
        let factor = syntax_factor("fn foo() { 1 + 1 }", "fn bar() { println!(\"hello\"); }");
        assert!((factor - 0.72).abs() < 1e-6, "{factor}");
        assert!((0.69 * factor) < 0.55);
    }

    #[test]
    fn full_function_pairs_keep_their_similarity() {
        let a = "fn total(xs: &[u32]) -> u32 {\n    let mut acc = 0;\n    for x in xs { acc += *x; }\n    acc\n}";
        let b = "fn sum_all(values: &[u32]) -> u32 {\n    let mut total = 0;\n    for value in values { total += *value; }\n    total\n}";
        let factor = syntax_factor(a, b);
        assert!(factor > 0.85, "{factor}");
    }

    #[test]
    fn repetitive_boilerplate_is_penalised() {
        let a = "for x in xs {\n    for x in xs {\n        for x in xs {\n        }\n    }\n}";
        let b = "for i in is {\n    for i in is {\n        for i in is {\n        }\n    }\n}";
        assert!(syntax_factor(a, b) < 0.80);
    }

    #[test]
    fn penalty_never_inflates_similarity() {
        assert!(
            syntax_factor(
                "fn a() { long enough body here }",
                "fn b() { long enough body here }"
            ) <= 1.0
        );
    }
}
