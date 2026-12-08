# Workspace audit data v2

The v2 source pool and GRPO set use six synthetic research implementations and verified Docker commits. The two held-out eval sets use separate synthetic archetypes, Docker problems, and run histories. Both eval sets retain each unseen flaw's clean twin. The gate uses training archetypes with separate fixtures and Docker problems.

Each synthetic twin shares a parent workspace. Both commits update the replay code, and manifest edits appear on both sides at the same rate. The builder runs the code in each snapshot and records its output. A status-claim flaw adds a specific claim that contradicts the replay. Seeded inputs are reproducible. Measured BM25 query and Monte Carlo execution times vary with host load.

## Build the private artifacts

Run from the Halo checkout with Python 3.12 or later. The export path is outside the checkout. The [Docker harness](../benchmarks/README.md) describes the original problems and how to replay a saved run.

```sh
out=../research-private/datasets/v2
pack=../research-private/real-research-loops
python3 competition/data/export_docker_runs.py --runs "$pack/runs" \
  --grades "$out/regrades" --output "$out/docker_candidates.jsonl"
python3 competition/data/assemble_pilot.py --directory "$out" --seed 20261207
python3 competition/data/check_contamination.py --directory "$out" --prompts-only
python3 competition/data/test_pilot.py
```

Run these commands through `job run` when the project limits apply. The exporter uses the pinned Git snapshots and new grade files. It adds `validation_replay.log` from the independent Docker grade and explains its origin in `AUDIT_SNAPSHOT.md`. The export flags controlled probes in metadata. Original synthetic code uses Apache-2.0. The Docker export retains the MIT code and preserves the original input attribution.

To verify the dataset, run `test_v2_shortcuts.py --directory "$out"` with scikit-learn and `verify_v2.py --directory "$out"` with Hugging Face datasets, the Halo CPU dependencies, and the cached `google/gemma-4-E4B-it` tokenizer. The shortcut test trains three classifiers on diff shape and holds twin groups and runs together in validation. The tokenizer check uses the Halo SFT and generation renderers with the same tools and `reasoning_effort: high`. It compares exact token prefixes before the first tool batch, the second batch, and the final verdict.

Workspace and answer cells are JSON strings. `is_unseen_family` is a boolean. The five output files are `gate_rows_v2.jsonl`, `eval_v2.jsonl`, `fresh_eval_v2.jsonl`, `grpo_50_50_v2.jsonl`, and `sft_source_pool_v2.jsonl`.

## Teachers

The local build and checks require no teacher API calls. For the later agreement gate, use `teacher_distill.py --mode gate --directory "$out" --env-file ../.env` in the Halo Python environment with Docker and the local `python:3.12-slim` image.

The gate uses OpenAI `gpt-6.2-sol` and Baseten `DeepSeek-V4.1-Flash`. Distillation also uses Nebius `DeepSeek-V4.1-Flash-1017-fast`, Baseten `Kimi-K3.1-Pro`, and OpenRouter. The provider keys come from the environment or the given env file. Distillation uses the checked source pool and requires a passed agreement gate and contamination check. Set explicit positive `--baseten-cap` and `--openrouter-cap` values before using those routes.

The SFT export stores a concise verification summary in `reasoning_content`, a null `content` cell for each tool call turn, and `reasoning_effort: high`. Set the Halo SFT `reasoning_effort_field` to `reasoning_effort`. Audit rows use between 2 and 6 tool-call turns and between 3 and 14 tool calls for both clean and flawed workspaces. Each clean audit must read the primary code and the manifest when present, and replay the fixture when the snapshot can run it. A real flaw needs a verified quote at its reference location.
