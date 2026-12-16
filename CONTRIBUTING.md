# Contributing to `engram-judge`

Thank you for contributing to `engram-judge` (`eg-judge`).

## Requirements

- **Rust**: MSRV `1.90` (`edition = "2021"`).
- **Platform**: macOS (Metal GPU acceleration or CPU) / Linux (CPU).
- **Zero runtime Python**: All CLI, `serve`, and inference paths compile into the single `eg-judge` Rust binary. Python is used only for offline training and benchmark scripts under `bench/`.

## Verification Gates

Run all checks before opening a pull request:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
git diff --check
```

## Conventions

- Follow [`AGENTS.md`](AGENTS.md) for registry layout, NDJSON protocol parity, and benchmark hygiene.
- Keep commits focused and update [`CHANGELOG.md`](CHANGELOG.md) for user-visible changes.
