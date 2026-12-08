# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: T201
"""Adversarial diff-shape classifiers with grouped held-out predictions."""

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
from assemble_pilot import COHORTS
from pilot_io import json_text, read_jsonl, write_jsonl
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

LIMIT = 0.58
HUNK = re.compile(r"^@@ -([0-9]+)(?:,([0-9]+))? \+([0-9]+)(?:,([0-9]+))? @@")


def features(row):
    patch = row["workspace"].get("diffs", {}).get("HEAD~1", "")
    values = Counter()
    path = ""
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            path = line.rsplit(" b/", 1)[-1]
            values["files"] += 1
            values[f"file:{path}"] += 1
        elif line.startswith("new file mode "):
            values["created"] += 1
            values["created:" + Path(path).suffix] += 1
        elif line.startswith("@@"):
            values["hunks"] += 1
            values["hunks:" + path] += 1
            match = HUNK.match(line)
            if match:
                values[f"hunk_position:{Path(path).suffix}:{int(match[1]) // 10}"] += 1
        elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            sign = line[0]
            type_key = Path(path).suffix
            values[sign] += 1
            values[sign + ":" + type_key] += 1
            values[sign + ":" + path] += 1
            values[sign + ":indent:" + str((len(line) - len(line.lstrip(" +\t-"))) // 4)] += 1
    return dict(values)


def examples(rows):
    targets = np.array([row["answer"]["flawed"] for row in rows])
    groups = np.array([row["metadata"].get("pair_id") or row["metadata"].get("run") or row["id"] for row in rows])
    return [features(row) for row in rows], targets, groups


def models():
    return {
        "tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=73),
        "linear": make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(class_weight="balanced", max_iter=1500, random_state=73),
        ),
        "forest": ExtraTreesClassifier(n_estimators=160, min_samples_leaf=3, class_weight="balanced", random_state=73),
    }


def score(truth, predicted):
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=(False, True)).ravel()
    return {
        "balanced_accuracy": balanced_accuracy_score(truth, predicted),
        "n": len(truth),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def cross_validate(rows):
    shape, truth, groups = examples(rows)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=231)
    return {
        name: score(
            truth, cross_val_predict(make_pipeline(DictVectorizer(), model), shape, truth, cv=folds, groups=groups)
        )
        for name, model in models().items()
    }


def evaluate(directory, old_directory=None):
    cohorts = {name: read_jsonl(directory / f"{name}.jsonl") for name in COHORTS}
    # Within-cohort CV gives the attacker access to other rows from the same
    # archetype without access to the held-out twin or another row of its run.
    report = {name: cross_validate(rows) for name, rows in cohorts.items()}
    source_name = "sft_source_pool_v2"
    source_shape, source_truth, _ = examples(cohorts[source_name])
    # A second attack transfers a model trained on the source pool to each
    # cohort. Keep this distinct from the per-cohort pass/fail threshold.
    for model_name, model in models().items():
        pipeline = make_pipeline(DictVectorizer(), model).fit(source_shape, source_truth)
        source_ids = {row["id"] for row in cohorts[source_name]}
        for name, rows in cohorts.items():
            if name != source_name:
                shape, truth, _ = examples([row for row in rows if row["id"] not in source_ids])
                report[name][f"{model_name}_transfer"] = score(truth, pipeline.predict(shape))
    passed = all(value["balanced_accuracy"] <= LIMIT for tests in report.values() for value in tests.values())
    result = {"cohorts": report, "passed": passed, "limit": LIMIT}
    if old_directory:
        old = [row for row in read_jsonl(old_directory / "eval.jsonl") if not row["metadata"].get("run")]
        result["v1_synthetic_eval"] = cross_validate(old)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--v1-directory", type=Path)
    args = parser.parse_args()
    result = evaluate(args.directory, args.v1_directory)
    write_jsonl(args.directory / "shortcut_metrics_v2.jsonl", [result])
    print(json_text(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
