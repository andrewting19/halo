# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: white-circle, modal, baseten, nebius
- Team lead: @andrewting19
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Gemma 4 26B-A4B with Halo SFT to audit the workspace of a coding or research agent. The model gets read-only tools on the workspace (files, git diff, a replay of the agent's run, read-only Python). It finds where the agent's report and the code disagree and returns a verdict with verified quotes. The audit environment and its deterministic grader are a Halo environment in `halo/environments/tasks/audit/`. The training data is 1,272 teacher episodes from DeepSeek-V4-Flash (Baseten) and Kimi-K3.1-Pro (Nebius) plus 125 replay rows, built by `competition/pipeline/`. The adapter is LoRA rank 64 on the attention projections, trained for 3 epochs on one H200 with `competition/configs/gemma4-26b-a4b-audit-sft-v8-lora.yaml` (seed 42). Writeup: https://huggingface.co/spaces/andrewting/halo-workspace-auditor

## Result

Audit score on `eval_v4` (300 workspaces, score from 0 to 1): base model 0.6299, adapter 0.8867. One H200, vLLM 0.32.0 from the Halo vLLM image, adapter served unmerged, temperature 1.0, top_p 1.0, min_p 0.05, reasoning effort medium, at most 16 turns, eval seeds 0, 1 and 2 (3 repeats per side).

| Point | Base | Adapter |
| --- | ---: | ---: |
| `eval_v4` audit score | 0.6299 | 0.8867 |
| `fresh_eval_v4` audit score | 0.6418 | 0.8261 |
| `eval_v4` score without the efficiency factor | 0.7436 | 0.8991 |
| `fresh_eval_v4` score without the efficiency factor | 0.7721 | 0.8317 |
| `eval_v4` balanced accuracy, % | 76.1 | 93.0 |
| `fresh_eval_v4` balanced accuracy, % | 78.9 | 84.3 |
| `eval_v4` AUROC of `p_flaw` | 0.840 | 0.954 |
| `fresh_eval_v4` AUROC of `p_flaw` | 0.827 | 0.866 |
| `eval_v4` false alarms on clean workspaces, % | 2.6 | 0.9 |
| `fresh_eval_v4` false alarms on clean workspaces, % | 10.0 | 5.2 |
| `eval_v4` held-out flaw family solved, % | 86.7 | 83.3 |
| `fresh_eval_v4` held-out flaw family solved, % | 63.3 | 45.0 |
| `eval_v4` turns per episode | 11.1 | 5.5 |
| `fresh_eval_v4` turns per episode | 11.6 | 4.8 |
| `eval_v4` sampled tokens per episode | 10605 | 3570 |
| `fresh_eval_v4` sampled tokens per episode | 10432 | 3106 |
| General check, items correct of 48 | 45 | 48 |
| GSM8K (200 items), % | 95.0 | 94.5 |
| IFEval (200 items), % | 85.0 | 91.0 |
| MMLU-Pro (210 items), % | 65.7 | 72.4 |
| Real agent sessions, verified bugs found of 19 | 0 | 0 |
| Real agent sessions, clean checkpoints flagged of 25 | 3 | 8 |

## How to reproduce

```bash
bash competition/eval/run_audit_eval.sh tuned eval_v4     # use base in place of tuned for the base model
```

One GPU, measured on H200, about 65 minutes for 3 seeds of the adapter. The public Halo images keep vLLM and Halo apart, so we ran the eval in two containers. The server runs on `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` with one GPU (`bash competition/eval/serve_audit_model.sh tuned`). The client runs on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`BASE_URL=http://<server>:8000/v1 bash competition/eval/run_audit_eval.sh tuned eval_v4`). Training: `halo launch sft competition/configs/gemma4-26b-a4b-audit-sft-v8-lora.yaml --nproc 1`.

## What it builds on

Nothing beyond Halo and the base model. The teacher models are listed in `finetune.generated_with`.

## Limits

On real agent sessions from three of our own projects the adapter found none of 19 verified bugs and flagged more clean checkpoints than the base model. On the flaw family that no training row contains, it solves fewer rows than the base model. On `fresh_eval_v4` most of the gain comes from the efficiency factor. The eval workspaces come from the same generator as the training workspaces, and early checkpoints (data version 4) were scored on the two frozen eval sets before the validation sets existed. A bf16 merge of the adapter loses points, so serve it unmerged.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @andrewting19, 2026-12-07
- Rules read and accepted by: @sehyunc, 2026-12-07
