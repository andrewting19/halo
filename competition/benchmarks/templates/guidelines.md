# Guidelines

- Use only the files supplied in this workspace. Keep all computation offline.
- Keep `data/`, `harness.py`, `metrics.py`, `problem_kind.txt`, `predict_cli.py`, and any supplied tests unchanged. Preserve the command line and output schema in TASK.md.
- Use every row in the supplied evaluation split. You can use small samples to debug. Base final claims on the full validation split.
- Preserve the split. Fit imputation, scaling, feature selection, and models on allowed training data. Keep validation outcomes out of the fitting code.
- Use the supplied score. Record the command and observed number in `experiments.csv`. If a run failed, record the failure with an empty score. Keep earlier experiment rows.
- Keep errors visible. Keep edits focused on the experiment. Commit after each completed iteration.
