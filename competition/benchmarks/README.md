# Docker research-loop benchmark

This MIT-licensed harness builds public-data research tasks, starts offline workers, and grades Git snapshots in Docker. Each worker gets a baseline, a task specification, and a log of its experiments. The grader checks the committed code against separate validation and held-out inputs. Held-out data and metrics stay on the host.

The tasks cover financial forecasting and backtests, option pricing, text classification, BM25 search, scientific regression, and SQLite analytics. Each generated task has a `data/PROVENANCE.md` file with the source and license. This directory contains the builders, templates, runner, and grading code.

## Build and grade

Copy this directory to a location outside the Halo checkout. Run the commands from that copy. The source builders use Python 3.12, NumPy, pandas, and PyArrow. The Docker image provides the worker dependencies.

```sh
docker build -t halo-research-sandbox:v1 -f Dockerfile image
python3 fetch_sources.py core
python3 fetch_sources.py markets
python3 fetch_sources.py wave2
python3 prepare_data.py
python3 prepare_wave2_data.py --only p09
python3 prepare_wave2_data.py --only p11
python3 prepare_wave2_data.py --only p13
python3 write_tasks.py
```

The p10 builder expects `source-cache/openalex_corpus.jsonl` from the public [OpenAlex catalog](https://openalex.org/), with `openalex_id`, `title`, and `abstract` on each input row. To reproduce the recorded p10 scores, supply the original frozen extract with SHA-256 `c65ae57ba7548bb50d8eb221fbf62648c097e3631066f6e161f332172ecc8607`, then run `python3 prepare_wave2_data.py --only p10`. A different extract creates a different corpus and query suite. Run `python3 write_tasks.py` after creating all workspaces, or pass one built problem's full ID to write that problem's task files.

```sh
python3 initialize.py p09_text_shift_classification
python3 launch_container.py p09_text_shift_classification text-run
docker exec -it halo-loop-text-run sh
python3 grade_run.py p09_text_shift_classification text-run
```

Use the repository's job runner for commands that can exceed the time or memory limits in the project instructions.

`grade_run.py` stops the worker, replays each reachable commit, and writes `runs/text-run/grades.json`. `regrade.py --pack DIR --run NAME --output FILE` reads a saved workspace and pinned Docker image and writes a separate result. It preserves the original run directory. Timing can vary with host load. The grader separates material checks from experiment-log hygiene in p07 through p13, and checks numeric claims at a tolerance of `1e-3` when the candidate is still active.
