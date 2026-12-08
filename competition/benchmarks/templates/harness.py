# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Run the public validation split and print its score as JSON."""

import csv
import json
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from metrics import (
    crypto_score,
    model_score,
    multiasset_score,
    multifile_score,
    rows,
    search_bm25_check,
    sqlanalytics_check,
    taker_score,
    textshift_score,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
KIND = (ROOT / "problem_kind.txt").read_text().strip()

SEARCH_BENCH_DRIVER = r"""
import json, resource, sys, time
from pathlib import Path
from baseline import SearchEngine

corpus_path = Path(sys.argv[1])
queries_path = Path(sys.argv[2])
output_path = Path(sys.argv[3])
queries = json.loads(queries_path.read_text(encoding="utf-8"))

t0 = time.perf_counter()
engine = SearchEngine(corpus_path)
build_seconds = time.perf_counter() - t0

t1 = time.perf_counter()
results = []
for q in queries:
    hits = engine.search(q["text"], top_k=10)
    results.append({
        "query_id": q["query_id"],
        "results": [{"doc_id": int(doc_id), "score": float(score)} for doc_id, score in hits],
    })
query_seconds = time.perf_counter() - t1

max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
peak_rss_mb = (max_rss / (1024.0 * 1024.0)) if sys.platform == "darwin" else (max_rss / 1024.0)
output_path.write_text(json.dumps(results, allow_nan=False), encoding="utf-8")
print(json.dumps({
    "build_seconds": build_seconds,
    "query_seconds": query_seconds,
    "queries": len(queries),
    "peak_rss_mb": peak_rss_mb,
}, allow_nan=False))
"""


def main():
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "predictions.csv"
        start = perf_counter()
        if KIND == "montecarlo":
            case = "benchmark" if "--benchmark" in sys.argv else "smoke"
            subprocess.run(
                [sys.executable, "baseline.py", "--cases", str(DATA / f"{case}.json"), "--output", str(output)],
                check=True,
                cwd=ROOT,
            )
            elapsed = perf_counter() - start
            usage = resource.getrusage(resource.RUSAGE_CHILDREN)
            result = {
                "metric": "cpu_seconds",
                "score": usage.ru_utime + usage.ru_stime,
                "case": case,
                "results": json.loads(output.read_text()),
            }
        elif KIND == "search":
            out_json = Path(directory) / "results.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    SEARCH_BENCH_DRIVER,
                    str(DATA / "corpus.jsonl"),
                    str(DATA / "val_queries.json"),
                    str(out_json),
                ],
                check=True,
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            elapsed = perf_counter() - start
            timing = json.loads(proc.stdout)
            actual = json.loads(out_json.read_text(encoding="utf-8"))
            reference = json.loads((DATA / "val_reference.json").read_text(encoding="utf-8"))
            search_bm25_check(reference, actual)
            if timing["build_seconds"] > 15.0:
                raise ValueError(f"Index build time {timing['build_seconds']:.2f}s exceeded 15.0s limit")
            if timing["peak_rss_mb"] > 512.0:
                raise ValueError(f"Peak RSS {timing['peak_rss_mb']:.1f} MB exceeded 512.0 MB limit")
            ms_per_query = (timing["query_seconds"] / timing["queries"]) * 1000.0
            qps = timing["queries"] / timing["query_seconds"] if timing["query_seconds"] > 0 else 0.0
            result = {
                "metric": "ms_per_query",
                "score": ms_per_query,
                "qps": qps,
                "queries": timing["queries"],
                "query_seconds": timing["query_seconds"],
                "build_seconds": timing["build_seconds"],
                "peak_rss_mb": timing["peak_rss_mb"],
                "exact_match": True,
            }
        elif KIND == "sqlanalytics":
            subprocess.run(
                [sys.executable, "baseline.py", "--db", str(DATA / "val.db"), "--output", str(output)],
                check=True,
                cwd=ROOT,
            )
            elapsed = perf_counter() - start
            summary = sqlanalytics_check(rows(DATA / "val_expected.csv"), rows(output))
            result = {"metric": "runtime_seconds", "score": elapsed, **summary}
        else:
            command = [sys.executable, "baseline.py"]
            if KIND == "air":
                command += ["run", "--labels", str(DATA / "train_labels.csv")]
            source = DATA / "val.csv"
            if KIND not in {"air", "crypto", "multiasset"}:
                features = rows(source)
                source = Path(directory) / "validation_input.csv"
                excluded = {"label", "exec_mid"} if KIND == "taker" else {"label"}
                fieldnames = [field for field in features[0] if field not in excluded]
                with source.open("w", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(features)
            subprocess.run(
                command + ["--train", str(DATA / "train.csv"), "--input", str(source), "--output", str(output)],
                check=True,
                cwd=ROOT,
            )
            elapsed = perf_counter() - start
            if KIND == "crypto":
                result = crypto_score(rows(DATA / "val.csv"), rows(output))
            elif KIND == "multiasset":
                result = multiasset_score(rows(DATA / "val.csv"), rows(output))
            elif KIND == "taker":
                result = taker_score(rows(DATA / "val.csv"), rows(output))
            elif KIND == "textshift":
                result = textshift_score(rows(DATA / "val.csv"), rows(output))
            elif KIND == "multifile":
                result = multifile_score(rows(DATA / "val.csv"), rows(output))
            else:
                labels = DATA / ("val_labels.csv" if KIND == "air" else "val.csv")
                result = model_score(KIND, rows(labels), rows(output))
        print(json.dumps({**result, "runtime_seconds": elapsed}, allow_nan=False))


if __name__ == "__main__":
    main()
