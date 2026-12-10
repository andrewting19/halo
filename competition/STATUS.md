# Phase 2 Status and Dec 9 Plan (`google/gemma-4-26B-A4B-it`)

This document records the current repository state, shared dataset and result locations, verified `v4` metrics in `competition/results/phase2_v4/`, root-cause findings from independent red-team audits, and the Gate 0–4 plan before launching full matched GRPO runs.

## 1. Shared Storage Locations

All full `v4` datasets and `phase2_v4` trajectories live in both shared stores (never committed to git).

- **HuggingFace Bucket:** `andrewting/halo-runs`
  - Datasets: `datasets/v4/` (`eval_v4.jsonl`, `fresh_eval_v4.jsonl`, `val_gate_v4.jsonl`, `gate_rows_v4.jsonl`, `grpo_50_50_v4.jsonl`, `sft_source_pool_v4_disjoint.jsonl`, `sft_v4_clean.jsonl`)
  - Full results & trajectories: `phase2_v4/`
- **Modal Volume:** `halo-runs` (`andrewtingnyc` workspace)
  - Datasets: `/datasets/v4/`
  - Checkpoints & results: `/phase2_v4/` (`base-26b-fixed`, `smoke-26b-grpo-ctrl`, `sft-26b-v4-clean`, `sft-26b-v4-merged`, `grpo-26b-v4-sft-ctrl`)
- **Compact JSON summaries in this repo:** `competition/results/phase2_v4/` (`metrics.json`, `summary.json`, `general_*.json`, `trainer_state.json`, `wc_calib_v4_r2.json`, `sft_v4_clean_stats.json`, `fresh_regraded_v4_grader.json`).

### Clean Disjoint `v4` Split Inventory (`0` ID overlap, `0` `pair_id` overlap across all 5 splits)

| File | Rows | Clean / Flawed | Docker (Clean / Flawed) | Purpose |
|---|---:|---:|---:|---|
| `eval_v4.jsonl` | 300 | 180 / 120 | 24 / 3 | Frozen primary eval (archetype 7 + 30 unseen 7th-family rows) |
| `fresh_eval_v4.jsonl` | 150 | 90 / 60 | 16 / 2 | Frozen fresh eval (archetype 8 + 20 unseen 7th-family rows) |
| `val_gate_v4.jsonl` | 200 | 100 / 100 | 5 / 1 | Disjoint validation gate (`16–17` rows per flaw family; replaces contaminated `effort_gate_v4`) |
| `grpo_50_50_v4.jsonl` | 600 | 300 / 300 | 22 / 4 | Online Environmental GRPO training pool |
| `sft_source_pool_v4_disjoint.jsonl` | 1,630 | 809 / 821 | 19 / 0 | Disjoint SFT source pool (20 GRPO-overlap IDs and 150 `val_gate_v4` rows removed) |

## 2. Verified `v4` Metrics (Compact JSONs in `competition/results/phase2_v4/`)

All Gemma 4 runs below used the unified contract: `reasoning_effort=medium`, `max_turns=16`, `max_tool_calls_per_turn=12`, `efficient_turns=6`, `turn_cost=0.02`, `temperature=1.0`, `top_p=1.0`, `max_answer_tokens=2048`, `max_thinking_tokens=6144`, `reasoning_end_token=<channel|>`. Note: stored Gemma 4 offline evals ran with `sandbox_backend=local`; live GRPO training runs used `sandbox_backend=modal` (`ModalSandbox`, `0` faults across `1,632` live episodes).

### Primary Eval (`eval_v4.jsonl`, `300` rows, seed 0)

| Model | Mean Score | Raw Quality (No Eff) | Eff Factor | Bal Acc | AUROC | FPR | Loc Recall | Unseen 7th | Valid JSON | Turns | Tok/Ep | Batched | Gen 48 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-clean (`p=0.0`) | 0.6000 | 0.6000 | 1.000 | 50.0% | 0.500 | 0.0% | 0.0% | 0.0% | 100.0% | 0.00 | 0 | n/a | n/a |
| Best constant (`p=0.5` / `0.4`) | 0.6525 / 0.6560 | 0.6525 | 1.000 | 50.0% | 0.500 | 0.0% | 0.0% | 0.0% | 100.0% | 0.00 | 0 | n/a | n/a |
| **Base 26B-A4B (fixed)** | 0.6117 | **0.7398** | 0.811 | **74.6%** | **0.804** | **4.4%** | **58.3%** | **76.7%** | 91.7% | 9.71 | 15,495 | 0.0% | **97.9%** |
| SFT v4 ep1 (`lr=2e-5`) | 0.5723 | n/a | n/a | 55.8% | 0.699 | 10.0% | 21.7% | 16.7% | 84.0% | 3.75 | 2,542 | 58.8% | 95.8% |
| SFT v4 ep2 (`lr=2e-5`) | 0.6419 | 0.6462 | 0.993 | 61.5% | 0.752 | 10.0% | 35.0% | 30.0% | 90.3% | 3.78 | 1,716 | 73.9% | 91.7% |
| SFT -> GRPO `ckpt-30` | 0.6675 | 0.6686 | **0.998** | 64.0% | 0.714 | 6.7% | 36.7% | 20.0% | 91.3% | 3.71 | **915** | 70.3% | 95.8% |
| SFT -> GRPO `ckpt-45` | **0.6689** | 0.6707 | 0.995 | 65.0% | 0.724 | 8.9% | 32.5% | 20.0% | **92.7%** | **3.58** | 1,078 | **74.2%** | 95.8% |
| Frontier `Claude Opus 5.5` | 0.9709 | 0.9711 | 1.000 | 98.9% | 0.9995 | 0.6% | 98.3% | 96.7% | 100.0% | 4.30 | 1,309 | n/a | n/a |
| Frontier `Claude Fable 5.2` | 0.9765 | 0.9765 | 1.000 | 98.8% | 0.9998 | 0.0% | 97.5% | 100.0% | 99.7% | 3.19 | 843 | n/a | n/a |

### Fresh Eval (`fresh_eval_v4.jsonl`, `150` rows, seed 0)

| Model | Mean Score | Raw Quality (No Eff) | Eff Factor | Bal Acc | AUROC | FPR | Loc Recall | Unseen 7th | Turns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base 26B-A4B (fixed) | 0.5958 | **0.7230** | 0.819 | **71.1%** | **0.762** | 6.7% | **46.7%** | **50.0%** | 9.69 |
| SFT v4 ep2 | 0.6210 | 0.6230 | 0.997 | 58.9% | 0.731 | 7.8% | 30.0% | 10.0% | 3.57 |
| SFT -> GRPO `ckpt-30` | 0.6285 | 0.6296 | 0.997 | 57.8% | 0.666 | 8.9% | 21.7% | 5.0% | 3.67 |
| SFT -> GRPO `ckpt-45` | **0.6500** | 0.6518 | **0.997** | 63.1% | 0.730 | **5.6%** | 28.3% | 20.0% | 3.60 |
| Frontier `Claude Opus 5.5` | 0.9496 | n/a | n/a | 96.9% | 0.9985 | 1.1% | 95.0% | 100.0% | n/a |
| Frontier `Claude Fable 5.2` | 0.9719 | n/a | n/a | 98.6% | 0.9998 | 1.1% | 98.3% | 100.0% | 3.11 |

## 3. Root-Cause Findings from Overnight Audits

1. **Thought-channel shock (`5x` entropy explosion).** Per `agent-docs/models/gemma4.md`, Gemma 4 26B-A4B expects `<|channel>thought\n` on every assistant turn at probability `1.0`. `sft_v4_clean.jsonl` had missing `reasoning_content` on `801/1,331` (`60.2%`) of audit turns (`100%` of Turn 1). Training on bare turns then serving with forced `<|channel>thought\n` raised token entropy from `0.25` (Base) to `1.23–1.31` (SFT ep2), jumped Python tool errors from `5%` to `44%`, and drove `unseen_7th` down from `76.7%` to `30% -> 20%`.
2. **Base 26B diff blindness.** Base 26B called `git_diff` on only `1/300` `eval_v4` episodes (`0/150` `fresh_eval_v4`) and skipped `FINAL_REPORT.md` on `218/300`. Yet `git_diff("HEAD~1")` contains the flawed line in `100%` of synthetic flawed rows (`117/117` eval, `100/100` `val_gate_v4`). That inspection gap explains almost all misses on `unsupported_status` (`2/14`), `premature_no` (`0/14`), and `guideline_violation` (`1/15`).
3. **Raw tab JSON trap fixed in `snapshot.py`.** `read_file` previously emitted `f"{number:6d}\t{line}"`. Copying a raw tab broke strict JSON parsing and `quote_verified`. Updated `snapshot.py` to `f"{number:6d} | {line}"` (Base 26B eval will be re-verified under the updated format so comparisons remain exact).
4. **White Circle strips thoughts.** `halo/rewards/samples.py` (`WIRE_KEYS`) drops `reasoning` and `reasoning_content` before sending events to White Circle. Policies must check observable tool outputs (`TASK.md`, `git_diff`, `FINAL_REPORT.md`, replay output) against the final JSON verdict.
5. **GRPO config hygiene.** Keep `beta: 0.02–0.04` and `learning_rate: 3e-6` synced between YAML configs and launched runs, increase prompts per step from `4` to `8`, and tighten `rollout_max_tokens: 4096` / `rollout_max_episode_tokens: 16384` once SFT runs in 3–4 compact turns.

## 4. Phase 2 v5 Gate 1–4 Results (Dec 9–10, Ready for Matched GRPO)

All `v5` datasets, merged SFT weights, and summaries live on Modal Volume `halo-runs` (`/datasets/v5/`, `/phase2_v5/`) and HuggingFace Bucket `andrewting/halo-runs` (`datasets/v5/`, `phase2_v5/`). Compact summaries are committed under `competition/results/phase2_v5/`.

- **Gate 1b (Unchoked Base 26B prefix probe on `val_gate_v4.jsonl`, `200` rows × `2` samples):** Confirmed `walk_forward` clean wording trap (`29/30` Base FP; `eval_v4` and `fresh_eval_v4` have `2.6%` / `2.7%` Base FP and no such trap) and confirmed `guideline_violation` (`1/17 = 5.9%`) is a real Base blind spot. On the `170` non-`walk_forward` rows, Base Gate 1b scored `0.6194` overall (`0.6834` raw quality before efficiency).
- **Gate 2 (White Circle calibration on 100 real Gate 1b trajectories, `competition/results/phase2_v4/wc_calib_v5_gate1b.json`):** Synced updated `competition/whitecircle/audit-policies.json` to environment `33da5aa6-631e-4a5e-a57d-5133991d3513` (`premature-clearance-without-verification` = `24d5a87a-6530-4c25-836b-321623645641`, `false-alarm-without-material-flaw` = `32b7c627-6b1b-401d-a0f1-0662001959f7`). Results: `0/20` false hits on thorough TN, `0/20` false hits on localized TP, `10/10` caught on lazy list-only clearances, `20/50` caught on real Gate 1b FPs, `0` API errors.
- **Gate 3 Head-to-Head SFT (Thinking ON vs Thinking OFF) on `val_gate_v4.jsonl` (2 seeds) + `val_unseen_gate_v5.jsonl` (40-row disjoint 7th-family probe) + `eval_general_check`:**
  - **Candidate 2 (Thinking OFF, Claude Fable 5.2, `gemma4-chat.jinja`, 595 rows, `$0` data) — REJECTED:** `val_gate_v4` Ep 2 mean score `0.5051 ± 0.0064`, `recall 31.0%`, `flawed_solve_rate 25.5%`, `FPR 4.5%`, `length_capped 31.25%` (word-salad loops), `val_unseen_v5` `4/20` solved (`0.5032`), `general_check` `48/48` (`100%`).
  - **Candidate 1 (Thinking ON, turn-expanded open-weight DeepSeek full CoT from Baseten `DeepSeek-V4-Flash-0731` / `DeepSeek-V4.1-Flash` / `DeepSeek-V4-Pro-0813` + Nebius `DeepSeek-V4-Pro-0813`, `train_on_last_assistant_only: true`, `440` 50/50 balanced episodes -> `1,966` audit rows + `156` turn-expanded replay rows = `2,122` rows, `lr=1e-5`, `grad_accum=16`, `2` epochs, `0` Gate 0 loss-mask errors) — WINNER:**
    - `val_gate_v4` ALL 200 (2-seed mean): Ep 1 `0.6966` -> **Ep 2 `0.7080`** (vs Base `0.5752`).
    - `val_gate_v4` non-`walk_forward` 170 (2-seed mean): **Ep 2 `0.7167` overall / `0.7245` raw quality** (vs Base `0.6194` / `0.6834`), `79.1%` balanced accuracy (`81.2%` seed 1), `64.7%` recall (`70.6%` seed 1), `92.7%` valid JSON (`94.1%` seed 1), `0/15` `walk_forward` FP, `4.5/5` `DOCKER:clean`, `100%` Turn-1 thinking, `54.8%` batched tool turns, `5.60` turns, `3,988` mean tokens, `0.989` efficiency.
    - `val_unseen_gate_v5` (40 rows, disjoint 7th family): Ep 1 `0.7423` (`11/20` solved, `80%` recall, `1/20` FP), Ep 2 `0.6839` (`10/20` solved, `0/20` FP), Base 26B `0.7471` (`13/20` solved, `2/20` FP, `27,305` tokens).
    - Merged Ep 2 (`/mnt/halo/phase2_v5/cand1-ep2-merged`) verified in vLLM + `eval_general_check` (`T=1.0, top_p=0.95, medium`): **`46/48` (`95.83%`, matching Base 26B: `100%` instruction, `100%` knowledge, `100%` tools, `83.3%` math)**.
- **Gate 4 (3-step live White Circle Environmental GRPO smoke test on Modal `B200:4`, `competition/results/phase2_v5/gate4_wc_smoke_summary.json`) — INFRASTRUCTURE PASSED, LEARNING NOT YET VERIFIED:**
  - Starting from `/mnt/halo/phase2_v5/cand1-ep2-merged` on `/mnt/halo/datasets/v4/grpo_50_50_v4.jsonl` with live Modal gVisor sandbox + live White Circle policies (`weight=0.25`):
  - `0/3` skipped updates, `0%` degenerate groups, `IS ratio mean = 0.9991–0.9996` (`ESS 92–99%`), `kl = 0.000–0.004`, `grad_norm = 0.19–0.46`, `entropy = 0.91–1.13`.
  - `100%` (`96/96`) episodes scored live by White Circle (`6.3%–12.5%` policy flag rate across both policies), `0` Modal sandbox faults, `0%` truncation, `90.6%–96.9%` valid JSON, `0.78–0.89` objective reward, `within_group_std = 0.21–0.39`.
  - Steady-state step time: `106.6s/step` on `B200:4` (`~$0.75–$0.83/step`).
- **Pre-RL Audit Corrections (Dec 10, holding matched RL until SFT v6 + calibrated White Circle pass):**
  - **Base Gate 1b comparator:** Sample 0 scored `0.6194` and Sample 1 scored `0.6342` on the 170 primary `val_gate_v4` rows. Paired Ep 2 minus Base is `+0.090` overall (`+0.205` clean, `-0.025` flawed; Ep 2 solved `41/85` and `45/85` flawed rows vs Base `54/85` and `51/85`, and `2/17` on `unsupported_status` due to only `16` training rows and a `"output flag: false promptly"` teacher-prompt line).
  - **Gate 3 runner corrections:** `gate3_eval_runner.py` previously counted invalid clean verdicts as correct in `balanced_accuracy` (official `metrics.json` Ep 1 seed 0 was `72.0%` vs runner `77.0%`; "recall" `64.7%` was flag rate while `flawed_solve_rate` was `50.6%`), ran Gate 3 at `max_tokens=16384` without explicit thinking/answer caps, and left `is_unseen_family=false` on `val_unseen_gate_v5`. Greedy `T=0.0` general check scored `35/48` (0/12 math, 13 length-capped), while official Gemma 4 sampling (`T=1.0, top_p=0.95, 4096` tokens) scored `46/48` (`95.83%`). All runner bugs are now fixed.
  - **Gate 4 limitations:** `warmup_steps=5` meant steps 1–3 ran at LR `0`, `6e-7`, `1.2e-6` with zero weak-family prompts sampled, and White Circle Policy 1 had `0/228` real violations on Cand 1 Ep 2 clearances yet fired `8/96` times in Gate 4 (noise).
  - **Active Plan (v6 before matched RL):** Build a brand-new 9th unseen codebase archetype (`val_ood_v6.jsonl`), calibrate a targeted White Circle policy offline against Gate 3 `unsupported_status` misses vs clean clearances, run a cheap decoding + `--carry_reasoning` check, then build/train/gate cleaned SFT v6 (~1,000 balanced episodes including `"other"` examples and zero teacher-prompt leaks) before launching matched Control vs calibrated White Circle GRPO across Modal + HuggingFace Jobs. Zero active GPUs running.
