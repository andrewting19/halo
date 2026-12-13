# Data pipeline of the submitted adapter

These are the scripts that made the training data, the validation sets and the experiment runs of the submission. They ran from a working folder next to the Halo checkout, so most of them read and write `research-private/datasets/...`. That folder is the same as the dataset repos on HuggingFace:

| Path in the scripts | Public copy |
| --- | --- |
| `research-private/datasets/v8/sft_v8_keepall_1row_arrow` | `andrewting/workspace-audit-sft-v8` (default config, train and test splits) |
| `research-private/datasets/{v4,v6,v6_clean,v7,v8}/...` (inputs of `build_sft_v8.py`) | `andrewting/workspace-audit-sft-v8`, folder `sources/` with the same sub-paths |
| `research-private/datasets/v4/eval_v4.jsonl`, `fresh_eval_v4.jsonl`, `val_gate_v4.jsonl`, `v5/val_unseen_gate_v5.jsonl`, `v6/val_ood_v6.jsonl` | `andrewting/workspace-audit-eval` |

To run a script again, download the dataset repos into `research-private/datasets/` beside the checkout with the same layout. The scripts are copied here without changes, so paths and comments are as they were during the work. Four scripts of a separate evaluation on private projects are not included, because they read private repositories.

## How the training set was made

1. **Workspaces.** `competition/data/generate_workspaces.py` and `workspace_archetypes.py` write small research codebases from six training archetypes (`walk_forward`, `kpi_etl`, `monte_carlo`, `text_classification`, `unit_regression`, `bm25_retrieval`). Each workspace has a clean twin and a flawed twin. The flawed twin has one material flaw from one of six families: `reward_hacking`, `measurement_leakage`, `guideline_violation`, `arbitrary_limits_bloat`, `premature_no`, `unsupported_status`, or a seventh group `other`. The code runs, and the flaw changes the output. `competition/data/export_docker_runs.py` adds real workspaces from coding agents that worked on public-data research tasks in Docker (`competition/benchmarks/`). `competition/data/assemble_pilot.py` splits all of it into disjoint pools by twin pair, archetype and Docker problem. The eval sets use two archetypes that no training row uses (`stratified_uplift` in `eval_v4`, `constraint_schedule` in `fresh_eval_v4`) and one flaw family that no training row uses (`silent_error_or_unit_masking`).
2. **More training workspaces.** `build_sft_v6_other_pool.py` and `topup_sft_v6.py` add flaws of the `other` group that differ from the held-out family. `build_v8_mine_pool.py` writes 600 new training workspaces (more `guideline_violation` pairs, more `other` flaws, hard clean `monte_carlo` rows). `generate_v8_diverse_other_and_docker.py` adds 72 `other` rows that Kimi-K3.1-Pro wrote as code changes.
3. **Teacher episodes.** A teacher model audits each workspace inside Halo's `workspace_audit` environment with the same five read-only tools as the student. `build_sft_v6.py` used DeepSeek-V4-Flash on Baseten. `build_sft_v7.py` and `generate_v8_kimi_traces.py` used Kimi-K3.1-Pro on Nebius Token Factory (and a few calls on Baseten). The teacher prompt has no label and no hint. The full reasoning of each turn is kept.
4. **Filter and assemble.** `build_sft_v8.py` keeps an episode only if the verdict is correct, the quote is verbatim in the named file, no tool call failed, the text has no words that give away how the data was made, and the rendered conversation fits in 16,384 tokens. It balances clean and flawed episodes (636 each), adds the 125 general replay conversations of `competition/data/replay.py`, splits 95/5 by twin pair, and checks that no id, twin pair, quote or Docker problem is also in a held-out set. Rejection counts are in `competition/results/phase2_v8/sft_v8_stats.json`.

## Other scripts

- Validation sets: `build_val_unseen_gate_v5.py` (40 rows, unseen flaw family), `build_val_ood_v6.py` (70 rows, a ninth archetype `inventory_reorder`). These selected checkpoints and decoding settings. The two frozen eval sets were not used for selection.
- Training launch: `hf_run_sft_v7.py` (runs `halo launch sft <config> --nproc 1` on a HuggingFace Job and records peak memory). The v8 run used it with `configs/sft_v8_keepall_1row.yaml`.
- Evaluation launchers on HuggingFace Jobs: `launch_hf_gate_v8.py`, `launch_hf_final_frozen_eval.py`, `launch_hf_base_frozen_eval.py`, `launch_hf_public_general_eval.py`, `hf_eval_v7_gate.py`, `hf_decode_and_mine_v8.py`. Each one starts a vLLM server and runs `competition/eval/eval_audit.py` against it.
- GRPO and White Circle: `build_grpo_v6.py`, `launch_hf_grpo_v8.py`, `calibrate_whitecircle_v*.py`, `score_wc_v7_v4_audit.py`. The policies are in `competition/whitecircle/`.
- Frontier reference runs: `eval_anthropic_audit.py` (Anthropic API, same environment and grader).
- Earlier versions (`build_sft_v3.py` to `build_sft_v5_candidates.py`, `distill_opus_*`) made data that the final adapter does not use. They are here because the results of those versions are in `competition/STATUS.md`.
