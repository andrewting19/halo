#!/usr/bin/env python3
"""Split the reported eval score into the audit quality and the efficiency factor, for the base model and the adapter.

The score of an episode is clip(weighted terms - false-alarm penalty, 0, 1) * efficiency (AuditRewardConfig in
halo/environments/tasks/audit/grading.py). This script reads the saved results.json of the final 3-seed runs and
reports, per model and split, the mean score, the mean score divided by its efficiency factor ("raw"), the mean
efficiency factor, turns, sampled tokens and tool calls, as mean and standard deviation over the 3 seeds.

    python competition/pipeline/scripts/score_decomposition.py --base DIR --tuned DIR --output FILE

DIR holds <split>/seed<N>/results.json as eval_audit.py writes it.
"""

import argparse
import json
import statistics


def episode_stats(path):
    totals = {"score": [], "raw": [], "efficiency": [], "turns": [], "tokens": [], "tool_calls": []}
    for row in json.load(open(path)):
        grade = row["samples"][0]["trajectory"]["info"].get("audit_grade") if row["samples"] else None
        if not grade:
            totals["score"].append(0.0)
            totals["raw"].append(0.0)
            continue
        efficiency = grade["efficiency"] or 1.0
        totals["score"].append(grade["score"])
        totals["raw"].append(grade["score"] / efficiency if efficiency > 0 else 0.0)
        totals["efficiency"].append(efficiency)
        totals["turns"].append(grade["turns"])
        totals["tokens"].append(grade["generated_tokens"])
        totals["tool_calls"].append(grade["tool_calls"])
    return {key: statistics.fmean(values) for key, values in totals.items() if values}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--tuned", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    report = {}
    for split in ("eval_v4", "fresh_eval_v4"):
        for name, root in (("base", args.base), ("tuned", args.tuned)):
            per_seed = [episode_stats(f"{root}/{split}/seed{seed}/results.json") for seed in args.seeds]
            report.setdefault(split, {})[name] = {
                key: {
                    "mean": round(statistics.fmean(s[key] for s in per_seed), 4),
                    "std": round(statistics.stdev(s[key] for s in per_seed), 4),
                }
                for key in per_seed[0]
            }
    with open(args.output, "w") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
