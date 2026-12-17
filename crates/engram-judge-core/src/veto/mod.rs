//! Deterministic near-miss behavioral veto (single-site mutants and structural control-flow).

mod tokenize;

pub use tokenize::normalize_snippet;
use tokenize::OPS;

const NEGATORS: &[&str] = &["not", "!"];
const CONNECTORS: &[(&str, &str)] = &[("and", "or"), ("or", "and"), ("&&", "||"), ("||", "&&")];
const EARLY_EXITS: &[&str] = &["return", "raise", "throw", "?"];

const MAX_VETO_SITES: usize = 3;
const MAX_LCS_TOKENS: usize = 600;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VetoMode {
    Off,
    #[default]
    SingleSite,
    Structural,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VetoReason {
    None,
    SingleSiteMutant,
    ControlFlowDivergence,
}

impl VetoReason {
    pub fn is_vetoed(self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::SingleSiteMutant => "single_site_mutant",
            Self::ControlFlowDivergence => "control_flow_divergence",
        }
    }
}

/// Alias for `check_veto` returning the structured `VetoReason`.
pub fn check_veto_reason(left: &str, right: &str, lang: &str, mode: VetoMode) -> VetoReason {
    check_veto(left, right, lang, mode)
}

/// `true` when the two snippets share >= 85% of their normalized token frame
/// and differ by `1..=3` behavioural token edits (operator/literal/negation).
pub fn single_site_veto(left: &str, right: &str, lang: &str) -> bool {
    let a = normalize_snippet(left, lang);
    let b = normalize_snippet(right, lang);
    single_site_veto_tokens(&a, &b)
}

/// Evaluate the configured `VetoMode` over two code snippets.
pub fn check_veto(left: &str, right: &str, lang: &str, mode: VetoMode) -> VetoReason {
    if mode == VetoMode::Off {
        return VetoReason::None;
    }
    let a = normalize_snippet(left, lang);
    let b = normalize_snippet(right, lang);
    if single_site_veto_tokens(&a, &b) {
        return VetoReason::SingleSiteMutant;
    }
    if mode == VetoMode::Structural && structural_control_flow_divergence(&a, &b) {
        return VetoReason::ControlFlowDivergence;
    }
    VetoReason::None
}

/// Token-level single-site veto over already-normalized token streams.
pub fn single_site_veto_tokens(a: &[String], b: &[String]) -> bool {
    let (prefix, suffix) = outer_matches(a, b);
    let la = &a[prefix..a.len() - suffix];
    let rb = &b[prefix..b.len() - suffix];
    if la.is_empty() && rb.is_empty() {
        return false;
    }
    if is_behavioural_hunk(la, rb) || uniform_connector_swap(la, rb) {
        return true;
    }
    multi_site_veto(la, rb, a.len().max(b.len()), prefix + suffix)
}

fn outer_matches(a: &[String], b: &[String]) -> (usize, usize) {
    let mut prefix = 0;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix < a.len() - prefix
        && suffix < b.len() - prefix
        && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix]
    {
        suffix += 1;
    }
    (prefix, suffix)
}

fn lcs_table(la: &[String], rb: &[String]) -> (Vec<u16>, usize) {
    let (m, n) = (la.len(), rb.len());
    let cols = n + 1;
    let mut dp = vec![0u16; (m + 1) * cols];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            dp[i * cols + j] = if la[i] == rb[j] {
                dp[(i + 1) * cols + (j + 1)] + 1
            } else {
                dp[(i + 1) * cols + j].max(dp[i * cols + (j + 1)])
            };
        }
    }
    (dp, cols)
}

fn structural_control_flow_divergence(a: &[String], b: &[String]) -> bool {
    let total_len = a.len().max(b.len());
    let min_len = a.len().min(b.len());
    if total_len == 0 || min_len * 100 < 80 * total_len {
        return false;
    }
    let has_exit_diff = EARLY_EXITS.iter().any(|tok| {
        let ca = a.iter().filter(|t| t.as_str() == *tok).count();
        let cb = b.iter().filter(|t| t.as_str() == *tok).count();
        ca != cb
    });
    if !has_exit_diff {
        return false;
    }
    // Compare the non-identifier skeleton (keywords, operators, literals) so an
    // added guard introducing one new identifier does not shift v_k aliases.
    let skel = |tokens: &[String]| -> Vec<String> {
        tokens
            .iter()
            .filter(|t| !is_alpha_alias(t))
            .cloned()
            .collect()
    };
    let sa = skel(a);
    let sb = skel(b);
    let smax = sa.len().max(sb.len());
    if smax == 0 || sa.len().max(sb.len()) > MAX_LCS_TOKENS {
        return false;
    }
    let (prefix, suffix) = outer_matches(&sa, &sb);
    let sla = &sa[prefix..sa.len() - suffix];
    let srb = &sb[prefix..sb.len() - suffix];
    let equal_inner = if sla.is_empty() || srb.is_empty() {
        0
    } else {
        lcs_table(sla, srb).0[0] as usize
    };
    (prefix + suffix + equal_inner) * 100 >= 85 * smax
}

fn is_alpha_alias(tok: &str) -> bool {
    tok.starts_with('v') && tok.len() > 1 && tok[1..].bytes().all(|b| b.is_ascii_digit())
}

fn is_behavioural_hunk(la: &[String], rb: &[String]) -> bool {
    let literal = |t: &str| {
        t.starts_with(|c: char| c.is_ascii_digit())
            || (t.starts_with('-') && t[1..].starts_with(|c: char| c.is_ascii_digit()))
            || t.starts_with('"')
            || matches!(t, "true" | "false" | "True" | "False")
    };
    let swap = la.len() == 1
        && rb.len() == 1
        && ((OPS.contains(&la[0].as_str()) && OPS.contains(&rb[0].as_str()))
            || (literal(&la[0]) && literal(&rb[0])));
    swap || negation_edit(la, rb)
}

fn multi_site_veto(la: &[String], rb: &[String], total_len: usize, outer_equal: usize) -> bool {
    if la.len().max(rb.len()) > MAX_LCS_TOKENS || la.is_empty() || rb.is_empty() {
        return false;
    }
    let (m, n) = (la.len(), rb.len());
    let (dp, cols) = lcs_table(la, rb);
    let equal_inner = dp[0] as usize;
    if (outer_equal + equal_inner) * 100 < 85 * total_len {
        return false;
    }
    let (mut i, mut j, mut sites) = (0usize, 0usize, 0usize);
    while i < m || j < n {
        if i < m && j < n && la[i] == rb[j] {
            i += 1;
            j += 1;
            continue;
        }
        let (mut ni, mut nj) = (i, j);
        while ni < m || nj < n {
            if ni < m && nj < n && la[ni] == rb[nj] {
                break;
            }
            if ni < m && (nj == n || dp[(ni + 1) * cols + nj] >= dp[ni * cols + (nj + 1)]) {
                ni += 1;
            } else {
                nj += 1;
            }
        }
        if !is_behavioural_hunk(&la[i..ni], &rb[j..nj]) {
            return false;
        }
        sites += 1;
        if sites > MAX_VETO_SITES {
            return false;
        }
        i = ni;
        j = nj;
    }
    (1..=MAX_VETO_SITES).contains(&sites)
}

fn negation_edit(la: &[String], rb: &[String]) -> bool {
    for (short, long) in [(la, rb), (rb, la)] {
        if short.is_empty() && long.len() == 1 && NEGATORS.contains(&long[0].as_str()) {
            return true;
        }
        if long.len() == short.len() + 1 {
            let rest = if NEGATORS.contains(&long[0].as_str()) {
                &long[1..]
            } else if NEGATORS.contains(&long[long.len() - 1].as_str()) {
                &long[..long.len() - 1]
            } else {
                continue;
            };
            if rest == short {
                return true;
            }
        }
    }
    false
}

fn uniform_connector_swap(la: &[String], rb: &[String]) -> bool {
    if la.len() != rb.len() || la.is_empty() {
        return false;
    }
    let mut seen: Option<(&str, &str)> = None;
    for (x, y) in la.iter().zip(rb) {
        if x == y {
            continue;
        }
        let pair = (x.as_str(), y.as_str());
        if !CONNECTORS.contains(&pair) {
            return false;
        }
        match seen {
            None => seen = Some(pair),
            Some(first) if first == pair => {}
            Some(_) => return false,
        }
    }
    seen.is_some()
}
