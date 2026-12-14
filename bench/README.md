# Track A benchmark suite: `eg-judge` vs Kaggle-hosted LLMs

Reproducible, offline-first semantic-clone suite for `eg-judge`. Every pair is
generated from pinned public corpora and verified by executing code, never by
asking a model for a label.

## Slices

| Slice | Content | Label 1 | Label 0 |
|---|---|---|---|
| `s1_semantic` | Type-3/Type-4 clones vs length-matched same-repo hard negatives | 20 natural refactors + 3-family rewrites | unrelated same-repo pairs |
| `s4_near_miss` | single-site behaviour mutants vs verified clone controls | verified clone controls | mutants that fail the unit tests |
| `s5_boilerplate` | short true clones vs unrelated short helpers | short clones | unrelated short helpers |

Python sources come from `python-attrs/cattrs` (MIT) and `psf/requests`
(Apache-2.0); Rust sources from `clap-rs/clap` (MIT OR Apache-2.0) and
`BurntSushi/ripgrep` (MIT OR Unlicense). `manifest.json` pins every commit and
records the SHA-256 of each dataset file.

## Ground truth

- Python: the candidate source is `exec`-ed against the real module namespace and
  compared with the pristine function on five deterministic inputs.
- Rust: the candidate compiles with `rustc --test` next to the pristine function
  and must satisfy `assert_eq!` on five primitive argument lists.
- Mutants (`S4`, label 0) must *fail* that same assertion.
- `S1` gates: `token_jaccard >= 0.15`, every identifier alpha-renamed, a real
  structural change (normalised AST/token shape differs), and a length-only
  ROC-AUC in `[0.46, 0.54]` for both languages.

## Commands

```sh
PY=/path/to/venv/bin/python
$PY bench/scripts/build_datasets.py                 # build + verify + manifest
$PY bench/scripts/run_judge_bench.py --datasets bench/datasets/python_all.jsonl \
    bench/datasets/rust_all.jsonl --arm eg-judge-metal --device metal --out bench/results/arm-metal.jsonl
$PY bench/scripts/run_judge_bench.py ... --arm llm:openai/gpt-5.4-nano-2026-03-17 --workers 8 ...
$PY bench/scripts/analyze_results.py --results bench/results/arm-*.jsonl \
    --datasets bench/datasets/python_all.jsonl bench/datasets/rust_all.jsonl
```

`build_datasets.py` needs the corpus runtime dependencies (`attrs` for cattrs)
and a Kaggle model-proxy `.env` for the rewrite step only. Corpora are cloned
into `bench/.corpus/`; `bench/results/` and `bench/.corpus/` are gitignored.

## Arms

| Arm | Protocol |
|---|---|
| `eg-judge-metal` | INT8 `f16`, `similarity --stdin`, `--device metal`, `P1` |
| `eg-judge-cpu` | same checkpoint, `--device cpu`, `P1` |
| `eg-judge-serve` | persistent `serve --warmup`, `--device metal`, `P1` |
| `hybrid` | `P1` plus a deterministic single-site operator/literal veto |
| `llm:<slug>` | Kaggle Model Proxy, prompt-only JSON, `LLM-Direct` |

Cost is never estimated: every batch records the Kaggle quota delta around it
(`arm-*.meta.json`).

## Leakage audit

`build_datasets.py --verify` hashes every pair side twice (raw SHA-256 and
normalised-token SHA-256) and checks both against the repositories' own
evaluation and training assets: `engram-judge/tests`, `engram-judge/scripts`,
`engram-judge/docs`, `engram/bench/kaggle-eval/groundtruth`, `engram/bench/corpus`,
and `engram/tests`. It also rejects the same pair appearing with two labels.
The counts land in `manifest.json` → `leakage_audit`, and a non-zero count fails
the gate. The check is not vacuous: a reference document injected into a pair is
detected (raw and normalised).

## Known scope limits

The executable-equivalence gate, not a token budget, caps the suite. Rust
free functions with primitive signatures are rare in `clap`/`ripgrep`, so the
Rust slices are smaller than the Python ones. `manifest.json` records the exact
counts and every deviation from the planned `60` positives per language.
