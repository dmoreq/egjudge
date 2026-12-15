# Frozen suite `bench/datasets` (revision `2026-12-14b`)

Composition is pinned by [`bench/suite_plan.json`](../suite_plan.json); corpora and licences by [`bench/manifest.json`](../manifest.json).
Cross-family rewrites come from [`bench/rewrites.lock.jsonl`](../rewrites.lock.jsonl), a read-only lock file, so a rebuild cannot drift with a live cache.

Rebuild (must be byte-identical to the digests below):

```sh
PYTHONHASHSEED=0 python3 bench/scripts/build_datasets.py --overwrite \
  --plan-file bench/suite_plan.json --rewrite-cache bench/rewrites.lock.jsonl --max-llm-calls 0
```

| Language | Pairs | `S1` | `S4` | `S5` | sha256 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| python | 319 | 200 | 80 | 39 | `6e7f5df7edc8cc940726436fffb59347afeb8a80249440f1a8b6b762a638dc34` |
| rust | 89 | 60 | 16 | 13 | `79faeb70161008b8679de601dc5787339321c7fedd0ab741fa7db2e1efcbb533` |

Total: **408 pairs**.

Every pair carries an executable check (`test_verified`): an `S1` positive passes a differential probe set, an `S4` mutant diverges on it.
`S1` hard negatives are same-repo and length-matched; the length-only AUC gate is `[0.46, 0.54]`.

Counts are computed from the JSONL files and win over any stale manifest value.
