<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg" />
    <img src="assets/hero.svg" width="100%" alt="engram-judge (eg-judge) — Offline Semantic Judge & ModernBERT Bi-Encoder" />
  </picture>
</p>

<p align="center">
  <a href="https://github.com/dmoreq/engram-judge/actions/workflows/ci.yml"><img src="https://github.com/dmoreq/engram-judge/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-blue.svg" alt="License" /></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/rust-1.90%2B-orange.svg" alt="Rust 1.90+" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/runtime-100%25%20offline-success.svg" alt="100% Offline" /></a>
  <a href="docs/usage.md"><img src="https://img.shields.io/badge/device-Metal%20%7C%20CPU-0EA5E9.svg" alt="Metal | CPU" /></a>
</p>

**Flags true duplicate code before your agent merges, refactors, or deletes a function: `0.995–1.000` F1, `0.9–8.7 ms` per pair on Metal, fully offline, `$0` per call.**

<p align="center">
  <strong>Offline semantic judge &amp; multi-task Matryoshka encoder for <code>engram</code>.</strong><br/>
  In-process Rust library (<code>engram-judge-core</code> + crate <code>egr-judge</code>, <code>engram_judge::JudgeEngine</code>) &amp; standalone CLI (<code>eg-judge</code>) &middot; Zero network &middot; Zero Python at runtime
</p>

<p align="center">
  <a href="#try-it-in-30-seconds">Try it</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#documentation">Documentation</a> &middot;
  <a href="#how-it-works">How It Works</a> &middot;
  <a href="#benchmarks">Benchmarks</a>
</p>

---

## Try it in 30 seconds

```sh
brew trust dmoreq/tap               # Homebrew 7 and later: trust a third-party tap once
brew install dmoreq/tap/eg-judge    # or grab a tarball from GitHub Releases (macOS arm64/x86_64, Linux x86_64 with glibc 2.39+)

(
  set -e
# Scratch model root: nothing under ~/.engram is written or replaced
root="$(mktemp -d)"
base="https://huggingface.co/DMoreQ/engram-judge-rust/resolve/v3"
mkdir -p "$root/rust-6l/encoder" "$root/rust-6l/tokenizer"
for f in encoder/config.json lazy.json model.safetensors recipe.json tokenizer/tokenizer.json tokenizer/tokenizer_config.json; do curl -fsSL "$base/$f" -o "$root/rust-6l/$f"; done
printf '%s\n' '{"schema":1,"default":"rust","languages":{"rust":{"dir":"rust-6l","checkpoint":"engram/rust-6l-v3","threshold":0.666,"max_len":2048}}}' > "$root/index.json"

eg-judge --model "$root" similarity --language rust \
  --text-a 'fn is_blank(s: &str) -> bool { s.trim().is_empty() }' \
  --text-b 'fn is_blank(input: &str) -> bool { input.trim().len() == 0 }'
)
```

```json
{"language":"rust","decision":"duplicate","similarity":0.863,"threshold":0.666,"latency_ms":18.9,"device":"metal","vetoed":false,"raw_cosine":0.981,"syntax_factor":0.88}
```

<p align="center">
  <img src="assets/demo.gif" width="100%" alt="eg-judge CLI judging a duplicate pair, a distinct pair, and a near-miss pair rejected by the deterministic veto" />
</p>

`--model "$root"` points `eg-judge` at the scratch directory, so the trial leaves any registry under `~/.engram/judge/models` untouched. The first run of a new binary compiles its Metal shaders. One first run took `8940.4 ms`. Subsequent runs took `12–19 ms`. The [Quick Start](#quick-start) installs all three languages for real.

---

## Quick Start

```sh
# Build the CLI from a clone of this repository
cargo install --path . --locked

(
  set -e
# Fetch the v3 checkpoints from Hugging Face (one-time; eg-judge itself never uses the network)
root=~/.engram/judge/models
for lang in python rust typescript; do
  d="$root/$lang-6l"; base="https://huggingface.co/DMoreQ/engram-judge-$lang/resolve/v3"
  mkdir -p "$d/encoder" "$d/tokenizer"
  for f in encoder/config.json lazy.json model.safetensors recipe.json tokenizer/tokenizer.json; do curl -fsSL "$base/$f" -o "$d/$f"; done
  if [ "$lang" != typescript ]; then
    curl -fsSL "$base/tokenizer/tokenizer_config.json" -o "$d/tokenizer/tokenizer_config.json"
  fi
done

# Register the three languages; skipped when a registry already exists
[ -f "$root/index.json" ] || cat > "$root/index.json" <<'JSON'
{
  "schema": 1,
  "default": "python",
  "languages": {
    "python": {
      "dir": "python-6l",
      "checkpoint": "engram/python-6l-v3",
      "threshold": 0.5702,
      "max_len": 512
    },
    "rust": {
      "dir": "rust-6l",
      "checkpoint": "engram/rust-6l-v3",
      "threshold": 0.666,
      "max_len": 2048
    },
    "typescript": {
      "dir": "typescript-6l",
      "checkpoint": "engram/typescript-6l-v3",
      "threshold": 0.65,
      "max_len": 1024
    }
  }
}
JSON

eg-judge --model "$root" languages
)
```

The registry line leaves an existing `index.json` alone; add a missing language to it by hand. Prefer the Hugging Face Hub CLI? Install it with `pipx install huggingface_hub` and run `hf download DMoreQ/engram-judge-<lang> --revision v3 --local-dir ~/.engram/judge/models/<lang>-6l`.

<details>
<summary>Install from a prebuilt tarball instead of Homebrew</summary>

Set `v` to the release version and `t` to `aarch64-apple-darwin`, `x86_64-apple-darwin`, or `x86_64-unknown-linux-gnu`:

```sh
v=1.3.0 t=aarch64-apple-darwin
u="https://github.com/dmoreq/engram-judge/releases/download/v$v/eg-judge-v$v-$t.tar.gz"
curl -fsSL "$u" -o "eg-judge-v$v-$t.tar.gz" &&
  curl -fsSL "$u.sha256" -o "eg-judge-v$v-$t.tar.gz.sha256" &&
  shasum -a 256 -c "eg-judge-v$v-$t.tar.gz.sha256" &&
  tar -xzf "eg-judge-v$v-$t.tar.gz" &&
  mkdir -p ~/.local/bin &&
  install "eg-judge-v$v-$t/eg-judge" ~/.local/bin/eg-judge
```

</details>

Judge a pair with `eg-judge similarity` as shown above. The library API for `engram` (`--features judge`), the `serve` NDJSON pipe, `--stdin` batches, thresholds, and exit codes are in the [Usage Guide](docs/usage.md).

---

## Documentation

| Guide / Report | Details |
|---|---|
| **[Documentation Index](docs/README.md)** | Full map of guides, model cards, and reports. |
| **[Usage Guide](docs/usage.md)** | CLI, `serve` NDJSON pipe, `--stdin` batch, and calibration. |
| **[`v3` INT8 Benchmark Report](docs/reports/v3-benchmark-report.md)** | Frozen Track A + TypeScript holdout evaluation. |
| **[Head-to-Head Kaggle LLM Report](docs/reports/llm-head-to-head-benchmark.md)** | Comparison vs frontier cloud LLMs. |
| **[Model Engineering Playbook](docs/reports/model-engineering-playbook.md)** | Dataset curation, quantization, and calibration workflow. |
| **[Model Cards](docs/models/python-6l.md)** | [Python 6L](docs/models/python-6l.md) · [Rust 6L](docs/models/rust-6l.md) · [TypeScript 6L](docs/models/typescript-6l.md) |
| **[Policies & Changelog](CHANGELOG.md)** | [Changelog](CHANGELOG.md) · [Bench Suite](bench/README.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md) |

---

## How It Works

`eg-judge` reads two code fragments, embeds each with a small per-language bi-encoder (`27.2 MB` INT8 checkpoint), and returns one JSON verdict:

1. **Embed**: each text is tokenized and encoded once; repeated texts are served from an in-process cache.
2. **Score**: `similarity = cosine * syntax_factor`. The syntax factor lowers the score of short or repetitive boilerplate pairs.
3. **Decide**: the pair is `duplicate` when `similarity` reaches the calibrated `threshold` of its language.
4. **Veto**: a deterministic structural check turns a near-miss pair into `distinct` with `vetoed: true` and a `veto_reason`, so a one-site change never passes as a duplicate. No LLM call is involved at any step.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-pipeline-dark.svg" />
    <img src="assets/architecture-pipeline.svg" width="100%" alt="engram-judge offline inference architecture pipeline" />
  </picture>
</p>

---

## Benchmarks

| Frontier Accuracy (`0.995–1.000` F1) | Sub-5ms Local Inference (`0.9–4.8 ms`) | Zero API Cost (`$0.00` · `27.2 MB`) |
|---|---|---|
| Matches `Claude Sonnet 5` and `Gemini 3 Flash` on S1 semantic F1 over frozen Track A (`408` Py/Rs pairs); `0.995` F1 on a `200`-pair TypeScript holdout. | Apple M3 Metal acceleration with persistent NDJSON `serve` pipe and deterministic single-site behavioral veto. | Compact per-row INT8 Safetensors checkpoints run 100% offline with zero external tokens or rate limits. |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-pareto-dark.svg" />
    <img src="assets/bench-pareto-light.svg" width="100%" alt="Pareto Frontier: S1 Semantic F1 vs p50 Latency" />
  </picture>
</p>

- **`~350×` (Python) to `~900×` (Rust) lower p50 latency than `claude-sonnet-5` / `gemini-3-flash-preview`**: `2.4 ms` / `0.9 ms` (`eg-judge` v3, Metal) vs `828–906 ms` API calls, at **`$0.00 / 1k`**.
- **Near-miss clone F1 `S4 = 1.000` with veto**: Deterministic single-site veto lifts `S4` F1 from `0.667` -> `1.000` (Python, `n=80`) and `0.545` -> `1.000` (Rust, `n=16`).
- **Compact & cross-language**: `27.2 MB` per-row INT8 checkpoints across Python (`0.995` F1), Rust (`1.000` F1), and TypeScript (`0.995` holdout F1, `8.7 ms`).

<details>
<summary>Full 10-arm benchmark matrix (Track A 408 pairs + TypeScript 200-pair holdout)</summary>

| Arm | Lang | `S1` Semantic F1 (`AUC`) | `S4` Near-Miss F1 | `S5` Boilerplate F1 | p50 Latency | Disk | Cost / 1k |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eg-judge` **v3** (INT8, `P1`) | Python | `0.995` (`1.000`) | `0.667` | **`1.000`** | **`2.4 ms`** | `27.2 MB` | `$0.00` |
| `Hybrid` **v3** (Metal + veto) | Python | `0.995` (`1.000`) | **`1.000`** | **`1.000`** | `2.4–4.8 ms` | `27.2 MB` | `$0.00` |
| `eg-judge` **v3** (INT8, `P1`) | Rust | **`1.000`** (`1.000`) | `0.545` | **`1.000`** | **`0.9 ms`** | `27.2 MB` | `$0.00` |
| `Hybrid` **v3** (Metal + veto) | Rust | **`1.000`** (`1.000`) | **`1.000`** | **`1.000`** | `0.9–2.7 ms` | `27.2 MB` | `$0.00` |
| `eg-judge` **v3** (INT8, `P1`) | TypeScript | **`0.995`** (`n=200`) | — | — | **`8.7 ms`** | `27.2 MB` | `$0.00` |
| `eg-judge` `v2` (INT8, `P1`) | Py / Rs | `1.000` / `0.966` | `0.667` / `0.545` | `1.000` / `1.000` | `3.2 / 1.1 ms` | `27.9 MB` | `$0.00` |
| `ibm/granite-4.0-h-small` | Py / Rs | `0.874` / `0.921` | `0.727` / `0.632` | `0.884` / `1.000` | `2,990 / 2,429 ms` | API | `~$0.00` |
| `anthropic/claude-sonnet-5` | Py / Rs | `1.000` / `0.983` | `1.000` / `1.000` | `1.000` / `1.000` | `906 / 899 ms` | API | `$0.45` |
| `google/gemini-3-flash-preview` | Py / Rs | `1.000` / `0.983` | `1.000` / `1.000` | `1.000` / `1.000` | `855 / 828 ms` | API | `$0.13` |
| `openai/gpt-5.4-nano` | Py / Rs | `0.990` / `0.983` | `0.963` / `0.923` | `1.000` / `1.000` | `1,063 / 946 ms` | API | `$0.06` |

</details>

<details>
<summary>Checkpoint evolution from v1.0 owl-int4 to v3</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/evolution-v1-v3-dark.svg" />
    <img src="assets/evolution-v1-v3.svg" width="100%" alt="engram-judge evolution from v1.0 owl-int4 to v3" />
  </picture>
</p>

</details>

---

## Research & Foundations

- **ModernBERT (`ettin-encoder-32m`)**: Distilled via Block-Influence layer selection into 6-layer per-language INT8 bi-encoders (`27.2 MB` per language).
- **RepoReuse ([arXiv:2609.35357](https://arxiv.org/abs/2609.35357)) & BigCloneBench**: Motivates gray-zone semantic clone arbitration paired with deterministic single-site behavioral veto (`S4 = 1.000`).

---

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at your option.
