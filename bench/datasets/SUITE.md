# Frozen suite `bench/datasets` (revision 2026-12-14b)

Composition is pinned by `bench/suite_plan.json` and the corpora in `bench/manifest.json`.

| Language | Pairs | S1 | S4 | S5 | sha256 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| python | 311 | 192 | 80 | 39 | `347a74192f3cc2c4b3c3863638f4ab07886a1d8c42c9f87494eb9acd08440207` |
| rust | 89 | 60 | 16 | 13 | `a4faf412b60a9d4c0690c68e137de4829fa4534a7c43706710a92541418ff038` |

Total: **400 pairs**.

Every pair carries an executable check (`test_verified`), and the S1 length-only AUC gate is `[0.46, 0.54]`.
`bench/datasets/manifest.json` is authoritative for corpora and per-slice counts as of its `generated_at`;
counts in this file are computed directly from the JSONL and win when the two disagree.
