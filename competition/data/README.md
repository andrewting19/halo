# Workspace audit pilot

The Python pipeline and original synthetic fixtures use Apache-2.0. The Docker run export keeps the MIT code and the input attribution in each commit's `data/PROVENANCE.md`. It uses committed files and public-source grading inputs from the p01–p08 problem pack. Private transcripts are outside the input paths.

## Build the inputs

Run from the Halo checkout with Python 3.12 or later. The output directory is outside the checkout. The `runs` argument points to the graded problem pack. Each named run needs `run.json`, `grades.json`, and the workspace Git history. Alternatively, the exported `docker_candidates.jsonl` can be used to reproduce every downstream split.

```sh
out=../research-private/datasets/v1-pilot
runs=../research-private/real-research-loops/runs
python3 competition/data/export_docker_runs.py --runs "$runs" --output "$out/docker_candidates.jsonl"
python3 competition/data/assemble_pilot.py --directory "$out" --seed 20261207
python3 competition/data/check_contamination.py --directory "$out" --prompts-only
python3 competition/data/test_pilot.py
```

The Docker exporter assigns complete problems to a single split. p01, p05, p06, and p08 supply training cases. p02 and p07 supply the held-out eval. p03 and p04 supply gate cases. The export retains 28 real rows in the 200-row held-out eval. The 27 unseen-family rows have `metadata.split = "eval_unseen"`. The 100 fresh rows use a different seed and separate project and code templates. To generate fresh matched pairs for another seed:

```sh
python3 competition/data/generate_workspaces.py --seed 867234 --split fresh_eval --pairs 50 --output "$out/fresh_pairs.jsonl"
```

## Run the teachers

Use a Halo Python environment. On a Mac, the CPU-only dependency set in the command below can load the same workspace tools and grader. Install Docker and pull `python:3.12-slim` before starting if the image is missing. The Python audit tool uses a separate offline container with a read-only mount for each call.

The Nebius credential comes from the selected env file. The OpenAI credential comes from the shell. The pipeline records usage in `costs.jsonl` and reserves the maximum charge for each request before it starts. Use the same directory for retries so the budget includes earlier calls. The gate logs are indexed by attempt. Update the attempt number when repeating a complete gate after a change.

```sh
job run --project halo-pilot-data --owner "${CODEX_THREAD_ID:-halo-pilot}" --peak-gb 2 --wait -- \
  uv run --no-project --python 3.12 --with torch==2.11.0 --with transformers==5.24.1 \
    --with openai==1.109.1 --with requests==2.34.2 --with ray==2.58.0 \
    python competition/data/teacher_distill.py --mode gate --directory "$out" --env-file ../.env
```

After both models pass, repeat that command with `--mode distill`. The distiller accepts only tool conversations with the correct flag and failure category, a verbatim citation, one to five successful tool calls, and localization at the flaw on flagged rows. The audit conversation and objective source record share an ID. The training mix uses `pilot_sft.jsonl` with Halo's `conversation_field: messages` and `tools_field: tools`. The separate `pilot_sft_audit.jsonl` holds 500 audit conversations and the original replay adds 125 conversations. The three GRPO files each contain 300 workspace prompts.

```sh
python3 competition/data/check_contamination.py --directory "$out"
python3 competition/data/morning_audit.py --directory "$out"
```

The overlap checker compares exact snapshot contents, split lineage, and normalized token 5-gram Jaccard similarity at a threshold of 0.75. It compares each workspace only once when its source appears in both SFT and GRPO. Teacher generation depends on provider responses. Preserve the completed teacher logs with the corresponding model versions to reconstruct the accepted conversations exactly. Keep generated JSONL files and logs outside this checkout.

For a review before distillation, generate the replay separately and sample the GRPO prompts.

```sh
python3 competition/data/replay.py --output "$out/replay.jsonl"
python3 competition/data/morning_audit.py --directory "$out" --prompt-training
```
