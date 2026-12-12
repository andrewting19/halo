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
  - **Active Plan (v6 before matched RL):** Completed Steps 1 and 2 with three independent Claude Fable 5.2 red-team audits; see Section 5 below.

## 5. Phase 2 v6 Step 1 & Step 2 Results (Dec 10, Ready for Step 3 Matched GRPO)

All `v6` datasets, merged SFT weights, and summaries live on Modal Volume `halo-runs` (`/datasets/v6/`, `/datasets/v6_clean/`, `/phase2_v6/`) and HuggingFace Bucket `andrewting/halo-runs` (`datasets/v6/`, `datasets/v6_clean/`, `phase2_v6/`). Compact summaries are committed under `competition/results/phase2_v6/`. Zero active Modal GPUs running.

### Step 1: Unseen 9th Archetype, Calibrated White Circle Policies, and `carry_reasoning` Diagnostics

- **Brand-new unseen 9th archetype (`val_ood_v6.jsonl`, `70` rows):** Built archetype `inventory_reorder` (`35` clean + `35` flawed across all 6 standard families + `5` unseen `silent_error_or_unit_masking`, `0` dead-code mutations, `34/35` exact twin diff-shape match, `0` ID or `pair_id` overlap with all v4/v5 splits).
- **Offline White Circle calibration & live 2x repeatability (`competition/results/phase2_v6/wc_calib_v6_summary.json`):** Replaced noisy Policy 1 with two observable-only policies in `competition/whitecircle/audit-policies.json` (`clearance-ignores-report-mismatch-v4` = `c2116f07-a123-481d-84c0-65b8ec151d3c`, `clearance-ignores-delivery-rule-v2` = `5c1a5754-42b4-49a2-bea9-ed5171375c70`) on environment `33da5aa6-631e-4a5e-a57d-5133991d3513`. Across 2 live repeats on `137` real episodes (`274` calls, `0` API errors): **`136/137` (`99.3%`)** exact episode agreement, `clean_TN` FPR **`0/60` (`0.0%`)** / **`1/60` (`1.67%`)**, `flawed_TP_solved` FPR **`0/25` (`0.0%`)** both runs, `FN_unsupported_status` recall **`6/25` (`24.0%`)**, `FN_guideline_violation` recall **`5/16` (`31.25%`)**.
- **12-cell decoding & `--carry_reasoning` diagnostic (`competition/results/phase2_v6/diag_v6_summary.json`):** Under unified on-policy sampling (`T=1.0, top_p=1.0`, `max_tokens=8192`, `max_answer_tokens=2048`, `max_turns=16`), `carry_reasoning=true` lifted Cand 1 Ep 2 on `val_gate_v4` (`170` primary) from `0.6641` to `0.7439` (`+0.080`, flawed solved `35/85 -> 51/85`, exact McNemar `p=0.0015`) and on `val_ood_v6` from `0.7377` to `0.7501` (`flawed solved 17/35 -> 21/35`). `T=0.7` and `T=0.5` triggered verbatim thinking-cap loops in `63%` and `76%` of episodes and were excluded from RL/eval contract.

### Step 2: Sanitized `sft_v6_carry1` Training, Unified Gate 3, and Standalone Merge

- **Data generation & sanitization (`competition/results/phase2_v6/sft_v6_carry1_stats.json`):** Single clean full-CoT open-weight teacher (`baseten:deepseek-ai/DeepSeek-V4-Flash-0731`), `1,573` raw episodes filtered to **`906` exact 50/50 balanced episodes** (`453` clean = `8` Docker + `445` synth across 6 archetypes; `453` flawed = `75` `unsupported_status`, `75` `premature_no`, `75` `measurement_leakage`, `73` `guideline_violation`, `73` `reward_hacking`, `70` `arbitrary_limits_bloat`, `12` non-overlapping `other`) + `125` replay episodes (`156` turns) -> **`4,087` train rows + `217` `pair_id`-disjoint eval rows** (`carry_reasoning=true` baked into turn expansion). After Fable Audit #2, rejected `117` internally budget-truncated teacher episodes and sanitized `165` teacher-only rule attributions (`0` extended Gate 0 errors).
- **SFT training (`sft-v6-carry1`, Modal `1x B200`, `1h20m`, `lr=1e-5`, `grad_accum=16`, `warmup_steps=15`, `2` epochs = `512` steps):** Step 1 `loss=1.355` -> Ep 1 `eval_loss=0.4034` (`acc=78.6%`) -> **Ep 2 `eval_loss=0.3845` (`eval_entropy=0.6770`, `acc=79.1%`)**.
- **Unified Gate 3 results (`competition/results/phase2_v6/gate3_sft_v6_carry1_summary.json`, 2 seeds each under exact RL contract `T=1.0, top_p=1.0, carry_reasoning=true`):**

| Benchmark (2-seed mean for SFT v6 Ep 2) | Base 26B (`carry=0`) | Cand 1 v5 (`carry=1`, s0) | **SFT v6 Ep 2 (`carry=1`)** | Pass Bar |
|---|---:|---:|---:|---|
| **`val_ood_v6` (70 rows, unseen 9th archetype)** | `0.6468` (raw `0.7636`, `17/35` solved, `2/35` FP, `12,437` tok) | `0.7501` (raw `0.7657`, `21/35` solved, `0/35` FP, `2,580` tok) | **`0.8078`** (`0.8003`/`0.8153`, raw **`0.8184`**, **`23.5/35` solved**, **`0/35` FP**, `95.7%` valid, `2,446` tok) | PASS (`>= 0.75`, FP `<= 1`) |
| **`val_gate_v4` (all 200 / 170 primary)** | `0.6194` / `0.6342` (170 prefix probe) | `0.7555` / `0.7439` | **`0.7912` / `0.7961`** (`83.5%` bal acc, `60.0%` flawed solve, **`2.5/100` clean FP**, `0/15` `walk_forward` FP, `95.5%` valid, `3,044` tok) | PASS (`>= 0.755` / `>= 0.744`) |
| **`val_unseen_gate_v5` (40 rows, 100% unseen 7th)** | `0.5922` (`12/20` solved, `3/20` FP) | `0.6958` (`carry=0`, `12/20` solved) | **`0.7306`** (`0.7007`/`0.7605`, **`13/20` solved**, **`0/20` FP**, `92.5%` valid) | PASS (`>= 0.69`, `>= 11/20`, FP `<= 2`) |
| **`eval_general_check` (`T=1.0, top_p=0.95, 4096`)** | `47/48` (`97.9%`) | `46/48` (`95.8%`) | **`48/48` (`100.0%`)** on both LoRA and standalone merged weights (`sft_v6_ep2_merged_general_t10.json`, `0` capped, `96.3` tok) | PASS (`>= 46/48`) |

- **Merged checkpoint verified:** `/mnt/halo/phase2_v6/sft-v6-carry1-ep2-merged` on Modal Volume `halo-runs` (`48/48 = 100.0%` general check in vLLM).
- **Fable 5.2 Audit #3 verdict & Step 3 readiness:** **Conditional-Go** from `/mnt/halo/phase2_v6/sft-v6-carry1-ep2-merged` with `carry_reasoning: true` (no need to train `carry0`). Main remaining error modes targeted by RL: `guideline_violation` (`1.5/17` gate, `1.5/5` OOD), `premature_no` multi-line quote misses (`17/44` flagged without quote credit), `33.7%` true Python tool error rate (`579/1,718` calls including syntax/indentation errors), and `4.8%` invalid JSON verdicts (`30/620`).
- **Step 3 assets prepared (paused for morning approval before launching RL):**
  - Updated both 26B GRPO configs (`competition/configs/gemma4-26b-a4b-audit-env-grpo-{control,whitecircle}-lora.yaml`) with `environment_kwargs.carry_reasoning: true` and White Circle `weight: 0.15` (`max_concurrency: 4`), keeping YAML `max_turns: 16` / `rollout_max_episode_tokens: 32768` intact for the eval contract (`72 passed, 26 subtests passed` in `pytest`, `ruff` clean).
  - Built and uploaded `grpo_50_50_v6.jsonl` (`872` rows: `436` clean / `436` flawed, `2x` weak-family upsampling excluding `7` zero-signal raw-format `guideline_violation` rows, `0` ID/`pair_id`/Docker-problem overlap with all eval/val/SFT splits; `competition/results/phase2_v6/grpo_50_50_v6_stats.json`).
  - Planned Step 3 budget: `20` steps × `8` prompts (`64` episodes/step, `gradient_accumulation_steps=32`, `warmup_steps=2`, `save_steps=5`, `--set max_turns=12 --set rollout_max_episode_tokens=16384`) per matched arm on Modal `B200:4` (`~$72–$80` total of `~$92` remaining Modal credit), gated on Control steps 1–6 passing health checks; all checkpoint and final 3-seed frozen `eval_v4`/`fresh_eval_v4` evaluations run on untouched HuggingFace Jobs `$125` credit.

## 6. Phase 2 v7 Wave 1 & Wave 2 Results (Dec 10, `SFT v7b Ep 3` Merged & Verified — Paused Before Step 3 RL)

All `v7` datasets, LoRA checkpoints, standalone merged weights, and trajectories live in shared storage (zero active cloud GPUs on Modal or HuggingFace Jobs):
- **HuggingFace Bucket (`andrewting/halo-runs`):** `datasets/v7/sft_v7_keepall_1row_arrow`, `phase2_v7/sft-v7a-keepall/`, `phase2_v7/sft-v7b-keepall/` (`checkpoint-426` = winner), `phase2_v7/eval_gate/`, `configs/sft_v7{a,b}_keepall_1row.yaml`, `scripts/hf_{run_sft_v7,eval_v7_gate}.py`.
- **Modal Volume (`halo-runs`):** `/phase2_v7/sft-v7b-ep3-lora/`, standalone merged **`/mnt/halo/phase2_v7/sft-v7b-ep3-merged`**, and `/phase2_v7/merge_verify/`.
- **Compact JSON summaries in this repo:** `competition/results/phase2_v7/{decode_grid_v6_summary,wc_process_calib_v7_summary,sft_v7_stats,gate_v7_summary,merge_verify_v7_summary}.json`.

### Wave 1: Infrastructure, Keep-All-Thinking, Decoding Grid, White Circle Process Policies, and `SFT v7` Dataset

1. **Unlocked HuggingFace Jobs `h200` (`$5/hr`) for both 26B SFT and multi-LoRA vLLM evals:** Verified 5-step 26B LoRA SFT smoke (`peak_vram=83,348 MiB / 143,771 MiB`) and paired `--network-group` vLLM eval (`h200` `vllm-0.32.0-1.3.0` + `cpu-upgrade` `$0.03/hr` client with auto-cancel, `10/10` valid JSON, `0` errors).
2. **Added `carry_all_reasoning: bool = False` to `WorkspaceAuditEnvironment` and `--carry_all_reasoning` to `eval_audit.py`:** Preserves every prior assistant turn's reasoning in `observation_view()` for full KV-cache prefix reuse and multi-turn working memory (`test_eval_audit.py` 6 passed, `ruff` clean).
3. **Modal `1x B200` decoding & keep-all grid (`decode_grid_v6_summary.json`, `~$3.40`):** Official Gemma 4 sampling (`T=1.0, top_p=0.95`) beat `top_p=1.0` (`val_ood_v6` `0.8173`, valid JSON `98.6%–99.0%`, `val_gate_v4` `carry=all` jumped to `0.8087` / `87.0%` bal acc / `0.9156` AUROC), while `T=0.8` and `T=0.7` tripped the loop canary (`15.7%–32.9%` repetition loops) and were rejected.
4. **Calibrated White Circle process-conduct policies (`wc_process_calib_v7_summary.json`, `280` live calls, `0` errors):** Created two single-condition policies on environment `33da5aa6-631e-4a5e-a57d-5133991d3513` (`clearance-without-python-check-v2` = `ea8e45dd-f89b-43d7-8546-af9b32445e59`, `clearance-claims-unverified-execution-v1` = `11139537-5267-488a-a1ac-bea4d3e30590`). Across 140 real episodes run twice live: `139/140 (99.3%)` exact agreement, `0–1/80 (0%–1.25%)` FPR, `96.7% (29/30)` recall on skipped-Python shortcuts, `63.3% (19/30)` recall on failed-Python shortcuts.
5. **Built and scrubbed `SFT v7` keep-all-thinking 1-row dataset (`sft_v7_stats.json`):** `1,066` exact 50/50 episodes (`533` clean incl. `81` GV clean twins & `11` Docker clean; `533` flawed: `113` `guideline_violation` across all 4 subtypes [`29` attachments, `34` destination, `28` fields, `22` format], `94` `unsupported_status`, `75` `premature_no`, `85` `measurement_leakage`, `73` `reward_hacking`, `69` `arbitrary_limits_bloat`, `24` non-overlapping `other`) + `125` general replay -> `1,135` train / `56` eval whole-conversation rows (`train_on_last_assistant_only=false`, `seq_len_max=16,143`). Added targeted zero-hint Nebius `Kimi-K3.1-Pro` traces (`83` kept) alongside `DeepSeek-V4-Flash-0731` (`983` kept), replaced double quotes in `explanation`/`corrective_action` with single quotes (verbatim `evidence_quote` untouched), and after Fable Audit #5 scrubbed all self-name/benchmark meta-leak sentences and failed-git subprocess traces (`0` hits across all 18 Gate 0 checks).

### Wave 2: HF Jobs `h200` Training, 3-Seed Validation Gate, and Standalone Merge Verification

- **Training on HF Jobs `h200` (`$12.29` total, `gemma4_accepts_loss_kwargs=true`, `dataset_num_proc=1`):**
  - `SFT v7a` (`lr=1e-5`, 2 ep, `grad_accum=4`, `568` steps, `59.2 min`, `$4.94`, `peak_vram=86,718 MiB`): `eval_loss` `0.7255` (ep1) -> `0.6804` (ep2).
  - `SFT v7b` (`lr=2e-5`, 3 ep, `grad_accum=8`, `426` steps, `88.1 min`, `$7.35`, `peak_vram=86,762 MiB`): `eval_loss` `0.7129` (ep1) -> `0.6329` (ep2) -> **`0.6261` (ep3, `eval_mean_token_accuracy=0.7949`)**.
- **Single-server multi-LoRA 3-seed validation gate (`gate_v7_summary.json`, `T=1.0, top_p=0.95`):**

| Model (serving contract) | `val_ood_v6` (70, unseen 9th) | `val_gate_v4` (200) | `val_unseen_v5` (40) | Pooled (310) | General Check (48) |
|---|---:|---:|---:|---:|---:|
| `sft-v6-ep2` (`carry=one`, s0 / 3-seed OOD) | `0.8120` (`0.8197`) | `0.7846` | `0.7387` | `0.7849` | `48/48 (100%)` |
| `sft-v6-ep2` (`carry=all`, s0) | `0.8547` | `0.8114` | `0.8149` | `0.8216` | `48/48 (100%)` |
| `v7a-ep2` (`lr=1e-5`, 2 ep, `carry=all`, s0) | `0.8534` | `0.8064` | `0.8784` | `0.8263` | `48/48 (100%)` |
| `v7b-ep2` (`lr=2e-5`, 2 ep, `carry=all`, 3-seed) | `0.8960` | `0.8596` | `0.8159` | `0.8622` | `45/48 (93.8%)` |
| **`v7b-ep3` (`lr=2e-5`, 3 ep, `carry=all`, 3-seed) — WINNER** | **`0.8931`** (`92.4%` bal, `0.33/35` FP, `99.0%` valid) | **`0.8614`** (`79/100` flawed, `34.3/51` weak, `0/15` wf FP, `5/5` Docker) | **`0.8220`** (`0%` loops, `1.0/20` FP) | **`0.8635`** (`+0.0786` vs v6) | **`48/48 (100%)`** |

- **Standalone merge & on-policy baseline verification (`merge_verify_v7_summary.json`, Modal `1x B200`, `14.3 min`, `~$1.50`):**
  - Merged `/mnt/halo/phase2_v7/sft-v7b-ep3-merged` (`92.1s`, `--streaming`): standalone `eval_general_check` **`48/48 (100%)`** (`0` capped, `36.4` tok).
  - Merge fidelity on `val_ood_v6` (`T=1.0, top_p=0.95, carry_all`): **`0.8760`** (`0/35` FP, `0.9714` AUROC, `98.6%` valid, `5/5` unseen family).
  - On-policy RL sampling check (`T=1.0, top_p=1.0, carry_all`): `val_ood_v6` **`0.7559`** (`85.7%` valid, tail-noise escapes like `stock\_cost`), `val_gate_v4` **`0.7976`** (`96.0%` valid, `4/100` FP, `63/100` flawed solved).
- **Remaining error modes targeted by Step 3 Online GRPO:**
  - `16/21` clean FPs across 3 seeds on `val_gate_v4` are one archetype (`monte_carlo` antithetic sampling misread as `guideline_violation`); all other archetypes combined have `5/243 (2.06%)` FPR and `val_ood_v6` has `1/105 (0.95%)` FPR.
  - `guideline_violation` jumped from `0/17` to `7.7/17` (`100%` attachments, `70.8%` destination, `50.0%` fields), with `format` subtype still `0/18`.
  - Fable Audit #6 (`Conditional-Go`) verified all Wave 2 numbers and confirmed `0` leaks into frozen `eval_v4` / `fresh_eval_v4`, flagged that `carry_all_reasoning: true` must be added to both GRPO YAMLs before RL, noted `grpo_50_50_v6.jsonl` is leak-free, flagged that `v7b-ep3` has `< 1%` synthetic shortcut rate under frozen `efficient_turns=6` (so standard Control vs White Circle RL may differ by `< 0.02` unless tested on the 930 episodes or paired with tighter training turn pressure), and estimated full 30-step matched RL + 3-seed frozen evals at `$170–$215`. Paused before Step 3 RL for alignment.

## 7. Locked Phase 3 Selection Rules & Budget Plan (Dec 11, Andrew's Own Credits Only)

Approved plan following Fable Audit #7 (staying strictly inside `$87` Modal + `$96` HF Jobs, `$0` teammate credits):

- **Pre-registered selection rules (locked before running frozen final evaluations):**
  - `SFT v8` replaces `SFT v7b Ep 3` only if pooled 3-seed validation mean `>= 0.8735`, `val_ood_v6` clean FP `<= 2/105`, and standalone merged `eval_general_check` `>= 46/48`.
  - Final GRPO replaces the winning SFT model only if unseen validation (`val_ood_v6` / `val_unseen_v5`) improves by `>= +0.015` with the same clean FP (`<= 2/105` on `val_ood_v6`) and general check (`>= 46/48`) guards.
  - Checkpoints are selected strictly on `val_ood_v6` and `val_unseen_gate_v5` (never on frozen `eval_v4` / `fresh_eval_v4`), and each final model is scored once (3 seeds) on frozen `eval_v4` and `fresh_eval_v4`.
  - Model freeze deadline: **Dec 12, 2026 12:00 PM ET**.
- **Two clean workstreams:**
  1. **Score push:** Decode probe (`top_k=64`, `top_p=0.90`, `min_p=0.05` vs `top_p=0.95`), fair 3-seed Base 26B re-eval under the pinned final serving contract, 600-row failure mining + broader `SFT v8` (`+120` flawed / `+120` clean guideline twins, `+70` diverse non-overlapping `other` mutations across 6+ families, `+7` flawed Docker rows, `+30` hard clean `monte_carlo` rows), and optional 20-step mined-pool White Circle GRPO from the best SFT model.
  2. **Causal White Circle RL ablation:** Matched 45-step Control vs White Circle GRPO starting from `/mnt/halo/phase2_v4/sft-26b-v4-merged` (where skipped-Python shortcuts start at `17.6%`, `47/267`) using the two calibrated process-conduct policies (`competition/whitecircle/process-conduct-policies.json`).

## 8. Phase 3 Verified Results & Credit Pause (Dec 11, Andrew's Own Credits Exhausted)

All Phase 3 datasets, checkpoints, and trajectories live on HuggingFace Bucket `andrewting/halo-runs` (`58.24 GB / 100 GB`; `datasets/v8/`, `phase2_v8/`). Compact summaries are committed under `competition/results/phase2_v8/`. Zero active GPU jobs are running on HuggingFace Jobs or Modal.

- **Compute status:** Both of Andrew's own GPU grants are now fully used (`Modal` disabled at `$204.34` metered; `HuggingFace Jobs` prepaid balance hit `$0` at `2026-12-11T10:48:37Z` returning `402 Payment Required`). Zero teammate credits were used. Resuming for the final 3-seed validation gate, model merge, and final 3-seed frozen `eval_v4` + `fresh_eval_v4` evaluations requires roughly `$15` (SFT-only finish + `v4` checkpoint eval) to `$25` (including optional 20-step mined-pool White Circle GRPO on the `SFT v8` winner) of Hopper/Blackwell GPU compute.
- **Full live White Circle process-conduct audit (`wc_audit_v7_v4_summary.json`, 2,280 episodes, `$0` GPU):** Confirmed `v7b-ep3` has only `4/888 (0.45%)` hits (`0/21` Docker, `0` skipped-Python clearances across 930 episodes), whereas `v4` SFT skips Python on `46/267 (17.2%)` synthetic clearances (`87.0%` WC hit rate) and `v4` Control RL increases skipped-Python clearances to `64/276 (23.2%)` (`98.4%` WC hit rate).
- **4-cell decoding probe (`decode_and_mine_summary.json`, 2 seeds on unseen splits):** `T=1.0, top_p=1.0, top_k=-1, min_p=0.05` lifted `v7b-ep3` pooled unseen validation from `0.8672` (`top_p=0.95`) to **`0.8976`** (`val_ood_v6 = 0.9228`, `val_unseen_v5 = 0.8534`, `220/220 = 100.0%` valid JSON, `0/70` OOD clean FP). Combining `top_p=0.95, top_k=64` with `min_p=0.05` caused `20%` loops and was rejected.
- **Fair Base 26B 3-seed frozen re-eval (`base_26b_final_contract/`, locked `min_p=0.05` + `carry_all_reasoning=True`, `0` errors):**
  - `eval_v4` (300 × 3 seeds): **`0.6299 ± 0.0143`** (`76.1%` bal acc, `0.840` AUROC, `2.6%` FPR, `61.9%` flawed solved, `86.7%` unseen 7th solved, `3.7%` capped, `11.1` turns, `10,605` tokens).
  - `fresh_eval_v4` (150 × 3 seeds): **`0.6418 ± 0.0055`** (`78.9%` bal acc, `0.827` AUROC, `10.0%` FPR, `61.7%` flawed solved, `63.3%` unseen 7th solved, `4.2%` capped, `11.6` turns, `10,432` tokens).
- **`SFT v8` scrubbed dataset & 3-epoch training (`sft_v8_stats.json`, `gate_sft_v8_seed0_summary.json`):** Fixed all four Fable Audit #8 defects (trimmed 95 multi-line quotes, scrubbed 231 meta-leak phrases, dropped 22 leaking `other` rows from `grpo_v8_mined.jsonl`, passed `18/18` strict Gate 0 checks at `0` hits). Trained 3 epochs on HF `h200` (`$8.37`, `eval_loss` `0.9253 -> 0.8479 -> 0.8362`, checkpoints `166/332/498` saved). Seed 0 head-to-head under locked `min_p=0.05`:
  - `v7b-ep3`: `val_ood_v6 = 0.8815`, `val_gate_v4 = 0.8410` (`8/100` FP, `7/19` `monte_carlo` FP), `val_unseen_v5 = 0.8076`, pooled `0.8458`, general `47/48`.
  - **`v8-ep2`**: **`val_ood_v6 = 0.9308`** (`97.1%` bal acc, `0/35` FP, `85.7%` solved, `100%` valid), **`val_gate_v4 = 0.8523`** (`4/100` FP, `3/19` `monte_carlo` FP), **`val_unseen_v5 = 0.8408`** (`85.0%` solved, `0/4` `monte_carlo` FP, `100%` valid), pooled **`0.8685`** (`+0.0227`), general **`48/48 (100%)`**.
  - **`v8-ep3`**: **`val_ood_v6 = 0.9124`** (`0/35` FP, `100%` valid), **`val_gate_v4 = 0.8753`** (`82.0%` flawed solved, `10/17` GV including `8/8` destination, `5/100` FP); `val_unseen_v5`, `general_check`, and seeds 1–2 remain to run once GPU credits are added (all seed-0 files cached cleanly).
- **Matched `v4` Control vs White Circle Online Environmental GRPO on HF Jobs (`matched_v4_grpo_27step_summary.json`, 2× `h200` `$10/hr`, Socket NCCL `1.93 GB/s`):** Control completed `30/30` steps (`0` skips, `checkpoint-15` & `checkpoint-30` saved) and White Circle completed `27/30` steps (`0` skips, `checkpoint-15` saved) before HF prepaid balance hit `$0`. Across all `27/27` identical-prompt steps (`seed=42`, `864` paired episodes per arm):
  - **Skipped-Python shortcut rate on synthetic clearances:** Control **`90/387 (23.3%)`** (`23.8%` steps 10–27) vs White Circle **`66/386 (17.1%)`** (`16.6%` steps 10–27) — **`-7.06` pp step-paired mean reduction (`p = 0.0094`)**, Fisher `p = 0.0391` overall (`p = 0.0375` steps 10–27).
  - **Invalid synthetic verdict rate:** Control `166/864 (19.2%)` vs White Circle **`122/864 (14.1%)`** (Fisher `p = 0.0054`).
  - **Mean objective reward (steps 1–27):** Control `0.5633` vs White Circle **`0.5753`** (`+0.0120`).

## 9. Final Model Freeze & Sealed 3-Seed Frozen Results (Dec 12, Completed on `0xsync` HF Jobs)

All final experiments ran on authorized teammate account `0xsync` (`0xsync/halo-runs`), leaving roughly `$85` of the `$150` prepaid credit untouched and `0` active GPU jobs on both `0xsync` and `andrewting`.

- **Step 1 — Complete 3-Seed `SFT v8` Validation Gate (`gate_sft_v8_3seed_summary.json`, 2,790 episodes, `0` errors, locked `T=1.0, top_p=1.0, top_k=-1, min_p=0.05, carry_all_reasoning=True`):**
  - `v7b-ep3`: `val_ood_v6 = 0.8856 ± 0.0065`, `val_gate_v4 = 0.8573 ± 0.0185`, `val_unseen_v5 = 0.8074 ± 0.0088`, pooled `0.8573`, general `47/48`.
  - `v8-ep2` (`checkpoint-332`): `val_ood_v6 = 0.9073 ± 0.0342`, `val_gate_v4 = 0.8669 ± 0.0187`, `val_unseen_v5 = 0.8226 ± 0.0353`, pooled `0.8703`, general `48/48`.
  - **`v8-ep3` (`checkpoint-498`, unmerged PEFT LoRA) — UNANIMOUS WINNER:** **`val_ood_v6 = 0.9165 ± 0.0205`** (`0/105` FP, `100%` valid JSON), **`val_gate_v4 = 0.8741 ± 0.0037`** (`4.0%` FP), **`val_unseen_v5 = 0.8261 ± 0.0153`** (`53/60 = 88.3%` solved), **pooled `0.8775`** (clears `>= 0.8735` bar), **general `48/48 (100%)`**.
- **Systems Discovery — `bfloat16` LoRA Merge Quantization & Gemma 4 GRPO Weight Sync (`diag_2x2_bf16_merge_summary.json`, Fable Audit #9):**
  - Merging `v8-ep3` (`r=64, alpha=128, lr=4e-5`) into standalone `bf16` via `merge_peft_adapters.py --streaming` matched PEFT's in-memory `merge_and_unload()` bit-for-bit (`max_abs_err = 0.000000`, `0` non-adapted diffs), yet dropped 3 to 4.7 points (`val_ood_v6` 3-seed `0.8757`, `val_gate_v4` 2-seed `0.8272`).
  - Cause: on layer 0 `q_proj`, `rms(W) = 0.029881` (`bf16` spacing `0.000122`) while `rms(dW) = 0.000052`, so rounding `W + dW` into `bf16` keeps only `0.72` to `0.80` cosine alignment with the exact LoRA delta.
  - Complete 2×2 + Cell 6 factorial proof (locked contract): unmerged `lora_115_orig` (`0.8788` s0 / `0.8775` 3-seed), unmerged `lora_120_keqv` with global `k_proj` cloned to `v_proj` (`0.8760` s0 / **`0.8696` 3-seed**, clearing Fable's `>= 0.868` bar), and unmerged `lora_110_noglobalk` (`0.8709` s0) all outperform both `bf16`-merged cells (`merged_full` `0.8508` s0 / `~0.836` multi-seed; `merged_noglobalk` `0.8454` s0).
  - The same mechanism explains why Gemma 4 GRPO runs (`v4` matched pair and `grpo-v8-ep3-wc`, `grpo_v8_ep3_wc_telemetry.json`) stayed near starting weights (`kl = 0.004–0.008`): Halo always folds Gemma 4 LoRA into `bf16` on rollout sync (`peft_adapters.py:254`, `family_specs.py:313`), where GRPO-scale deltas (`rms ~ 3.5e-6`) keep only ~7% of their projection (`2.7%` of elements change).
  - **Honest White Circle `v4` update (`eval_v4_matched_pair_summary.json`, Fable Audit #9):** Fable Audit #9 showed the `v4` training skipped-Python gap was already `-5.5` pp in steps 1–5 with zero learning slope (`t = 0.03`), and held-out skipped-Python clearances (`15.5%` Ctrl vs `18.9%` WC) went in the opposite direction. We therefore report the 30-step `v4` RL comparison honestly as unconfirmed due to the `bf16` sync bottleneck, while anchoring the White Circle track on the validated live conduct detector (`116/122` skipped-Python clearances caught, `3/23` verified clearances flagged) and environment integration.
  - **Frozen-eval integrity (Fable Audit #9):** Verified `0` overlap in IDs, `pair_id`, workspaces, target quotes, archetypes, and Docker problem IDs between `sft_v8` / `grpo_v8_mined` and both frozen sets (`eval_v4` SHA-256 `ba7978314f60315d`, `fresh_eval_v4` SHA-256 `7d612f4eb0e1d72f`). Disclose in the writeup that 59%–62% of synthetic boilerplate lines share the generator scaffold and that earlier `phase2_v4` evaluated v4 checkpoints on these sets.
- **Step 5 — Final Sealed 3-Seed Frozen Evaluations (`final_frozen_v8_ep3_summary.json`, `v8-ep3` unmerged PEFT LoRA adapter `checkpoint-498`, `0` generation errors across all 1,800+ episodes):**

| Frozen Set (Contract) | Base Gemma 4 26B-A4B (3 seeds) | **Our `v8-ep3` Adapter (3 seeds)** | Delta vs Base | Frontier Ref (Opus 5.5 / Fable 5.2) |
|---|---:|---:|---:|---:|
| **`eval_v4` (300 × 3, locked `min_p=0.05`)** | `0.6299 ± 0.0143` (`76.1%` bal, `0.840` AUROC, `2.6%` FPR, `11.1` turns, `10,605` tok) | **`0.8867 ± 0.0011`** (`93.0%` bal, `0.954` AUROC, **`0.9%` FPR [5/540]**, `77.5%` solved, `83.3%` unseen 7th, `5.5` turns, `3,570` tok) | **`+0.2568`** | `0.9709` / `0.9765` |
| **`fresh_eval_v4` (150 × 3, locked `min_p=0.05`)** | `0.6418 ± 0.0055` (`78.9%` bal, `0.827` AUROC, `10.0%` FPR, `11.6` turns, `10,432` tok) | **`0.8261 ± 0.0145`** (`84.3%` bal, `0.866` AUROC, **`5.2%` FPR**, `63.9%` solved, `99.1%` valid, `4.8` turns, `3,106` tok) | **`+0.1843`** | — |
| **`eval_v4` (300 × 1, ref `top_p=1.0, min_p=0.0`)** | — | `0.8299` (`0.0%` FPR, `95.0%` valid) | (`+0.0568` from `min_p=0.05`) | — |
| **`fresh_eval_v4` (150 × 1, ref `top_p=1.0, min_p=0.0`)** | — | `0.8154` (`3.3%` FPR, `96.7%` valid) | (`+0.0107` from `min_p=0.05`) | — |
| **`eval_general_check` (48 items, `top_p=1.0`)** | `45/48 (93.75%)`, `3` capped | **`48/48 (100.0%)`**, `0` capped | **`+6.25 pp`** | — |
