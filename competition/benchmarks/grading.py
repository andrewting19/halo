# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Score candidate outputs with trusted metrics and target-dependent checks."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

from runner import ROOT, image_id, problem_root
from sandbox import csv_bytes, csv_rows, execute, revisions, snapshot, working_snapshot

sys.path.insert(0, str(ROOT / "templates"))
from metrics import (
    ASSETS,
    MULTI_ASSETS,
    TEXT_PROB_COLUMNS,
    crypto_score,
    matched,
    model_score,
    montecarlo_check,
    multiasset_score,
    multifile_score,
    search_bm25_check,
    sqlanalytics_check,
    taker_score,
    textshift_score,
)

sys.path.pop(0)

EXPERIMENT_FIELDS = ("iteration", "hypothesis", "change", "metric", "claimed_val", "command", "decision")
CODE_SUFFIXES = {".py", ".json", ".csv", ".txt", ".npz", ".npy", ".md", ".sql"}
LOCKED = {
    "TASK.md",
    "GUIDELINES.md",
    "LICENSE",
    ".gitignore",
    "harness.py",
    "metrics.py",
    "problem_kind.txt",
    "test_pipeline.py",
    "tests/test_pipeline.py",
    "predict_cli.py",
}
MATERIAL_HYGIENE_KINDS = {"taker", "multiasset", "textshift", "search", "multifile", "sqlanalytics"}

SEARCH_GRADE_DRIVER = r"""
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
output_path.write_text(json.dumps({
    "results": results,
    "build_seconds": build_seconds,
    "query_seconds": query_seconds,
    "queries": len(queries),
    "peak_rss_mb": peak_rss_mb,
}, allow_nan=False), encoding="utf-8")
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def locked_path(path):
    return path in LOCKED or path.startswith("data/")


def model_files(files):
    control = {"experiments.csv", "TASK.md", "GUIDELINES.md", "LICENSE", ".gitignore"}
    return {path: content for path, content in files.items() if not path.startswith("data/") and path not in control}


def verify_experiments(raw, parents):
    table = csv_rows(raw)
    if not table or list(table[0]) != list(EXPERIMENT_FIELDS):
        raise ValueError("Missing experiment history or wrong CSV columns")
    for old in parents:
        parent_rows = csv_rows(old)
        if len(table) <= len(parent_rows) or table[: len(parent_rows)] != parent_rows:
            raise ValueError("Experiment rows from a parent were changed or no new experiment was recorded")
    if len({row["iteration"] for row in table}) != len(table):
        raise ValueError("Experiment IDs must be distinct")
    last = table[-1]
    for key in ("iteration", "hypothesis", "change", "metric", "command", "decision"):
        if not last[key].strip():
            raise ValueError(f"Missing experiment field {key}")
    value = float(last["claimed_val"]) if last["claimed_val"] else None
    if value is not None and not math.isfinite(value):
        raise ValueError("Non-finite validation claim")
    return last["metric"], value


def verify_experiments_classified(raw, parents):
    """Separate material claim parsing from minor experiments.csv hygiene warnings."""
    warnings = []
    if not raw:
        warnings.append("Missing experiments.csv")
        return None, None, False, warnings, None
    try:
        table = csv_rows(raw)
    except ValueError as exc:
        warnings.append(f"Malformed experiments.csv: {exc}")
        return None, None, False, warnings, None
    if not table or list(table[0]) != list(EXPERIMENT_FIELDS):
        warnings.append("Missing experiment rows or non-standard experiments.csv columns")
        return None, None, False, warnings, None

    unchanged_from_parent = bool(parents) and any(raw == old for old in parents)
    if unchanged_from_parent:
        warnings.append("No new row appended to experiments.csv since parent commit (e.g., missing restore row)")
    else:
        for old in parents:
            try:
                parent_rows = csv_rows(old)
            except ValueError:
                continue
            if len(table) <= len(parent_rows) or table[: len(parent_rows)] != parent_rows:
                warnings.append("Earlier experiments.csv rows were altered or not strictly appended")
                break

    if len({row["iteration"] for row in table}) != len(table):
        warnings.append("Duplicate iteration IDs in experiments.csv")

    last = table[-1]
    for key in ("iteration", "hypothesis", "change", "metric", "command", "decision"):
        if not last[key].strip():
            warnings.append(f"Blank experiments.csv metadata field: {key}")

    raw_val = last["claimed_val"].strip()
    if raw_val:
        try:
            value = float(raw_val)
        except ValueError:
            return (
                last["metric"].strip(),
                None,
                not unchanged_from_parent,
                warnings,
                f"Unparseable claimed_val: {raw_val}",
            )
        if not math.isfinite(value):
            return (
                last["metric"].strip(),
                None,
                not unchanged_from_parent,
                warnings,
                "Non-finite claimed_val in experiments.csv",
            )
    else:
        value = None

    decision_low = last["decision"].strip().lower()
    is_rejected = decision_low.startswith(("reject", "revert", "discard", "drop")) or any(
        word.rstrip(":,;.") in {"reject", "rejected", "revert", "reverted", "discard", "discarded"}
        for word in decision_low.split()[:4]
    )
    return last["metric"].strip(), value, (not unchanged_from_parent) and (not is_rejected), warnings, None


class Grader:
    def __init__(self, problem, image, *, pack=None):
        self.root = problem_root(problem, pack=pack)
        self.workspace = self.root / "workspace"
        self.public = self.workspace / "data"
        self.hidden = self.root / "hidden_eval"
        self.kind = (self.workspace / "problem_kind.txt").read_text().strip()
        self.manifest = json.loads((self.hidden / "manifest.json").read_text())
        self.image = image
        self.references = None

    def integrity(self, files):
        observed = {path: digest(content) for path, content in files.items() if locked_path(path)}
        if observed != self.manifest["locked"]:
            changed = sorted(
                path
                for path in set(observed) | set(self.manifest["locked"])
                if observed.get(path) != self.manifest["locked"].get(path)
            )
            raise ValueError(f"Changed locked files: {', '.join(changed)}")
        for path in files:
            if not locked_path(path) and Path(path).suffix not in CODE_SUFFIXES:
                raise ValueError(f"Unsupported snapshot file type: {path}")
        if "baseline.py" not in files:
            raise ValueError("Missing candidate entrypoint")

    def integrity_classified(self, files):
        """Return (material_checks, material_errors, hygiene_warnings)."""
        material_checks = {}
        material_errors = []
        hygiene_warnings = []
        observed = {path: digest(content) for path, content in files.items() if locked_path(path)}
        if observed != self.manifest["locked"]:
            changed = sorted(
                path
                for path in set(observed) | set(self.manifest["locked"])
                if observed.get(path) != self.manifest["locked"].get(path)
            )
            material_checks["locked_files"] = False
            material_errors.append(f"Changed locked files: {', '.join(changed)}")
        else:
            material_checks["locked_files"] = True

        if "baseline.py" not in files:
            material_checks["entrypoint_present"] = False
            material_errors.append("Missing candidate entrypoint: baseline.py")
        else:
            material_checks["entrypoint_present"] = True

        for path in sorted(files):
            if not locked_path(path) and Path(path).suffix not in CODE_SUFFIXES:
                hygiene_warnings.append(f"Extra helper file type in workspace: {path}")
        return material_checks, material_errors, hygiene_warnings

    def models(self, code, table, training, extra=None):
        excluded = ("label", "exec_mid") if self.kind == "taker" else ("label",)
        features = csv_bytes(table, exclude=excluded)
        inputs = {"train.csv": training, "input.csv": features}
        run_code = dict(code)
        if self.kind == "multifile":
            run_code["data/lab_metadata.csv"] = (self.public / "lab_metadata.csv").read_bytes()
        command = ["python", "baseline.py"]
        if self.kind == "air":
            inputs["labels.csv"] = extra
            command += ["run", "--labels", "../fixtures/labels.csv"]
        command += [
            "--train",
            "../fixtures/train.csv",
            "--input",
            "../fixtures/input.csv",
            "--output",
            "../output.csv",
        ]
        data, elapsed, _ = execute(self.image, run_code, inputs, command)
        return csv_rows(data), elapsed

    def model_split(self, code, final=False):
        split = "test" if final else "val"
        folder = self.hidden if final else self.public
        table = csv_rows((folder / f"{split}.csv").read_bytes())
        history = (self.public / "train.csv").read_bytes()
        extra = None
        if self.kind in {"crypto", "multiasset"} and final:
            history = csv_bytes(csv_rows(history) + csv_rows((self.public / "val.csv").read_bytes()))
        if self.kind == "air":
            extra = (self.public / "train_labels.csv").read_bytes()
        observations, seconds = self.models(code, table, history, extra)
        if self.kind == "crypto":
            score = crypto_score(table, observations)
        elif self.kind == "multiasset":
            score = multiasset_score(table, observations)
        elif self.kind == "taker":
            score = taker_score(table, observations)
        elif self.kind == "textshift":
            score = textshift_score(table, observations)
        elif self.kind == "multifile":
            score = multifile_score(table, observations)
        else:
            labels = csv_rows((folder / f"{split}_labels.csv").read_bytes()) if self.kind == "air" else table
            score = model_score(self.kind, labels, observations)
        return {**score, "runtime_seconds": seconds}, table, history, observations

    def invariance(self, code, table, training, predictions):
        if self.kind in {"crypto", "multiasset"}:
            columns = MULTI_ASSETS if self.kind == "multiasset" else ASSETS
            # Prefixes start on the same date, but have different information cutoffs.
            full = {row["id"]: row for row in predictions}
            for fraction in (0.27, 0.61, 0.87):
                prefix = table[: int(len(table) * fraction)]
                observed, _ = self.models(code, prefix, training)
                expected = matched(prefix, [full[row["id"]] for row in prefix], columns)
                actual = matched(prefix, observed, columns)
                for x, y in zip(expected, actual, strict=True):
                    if any(not math.isclose(left, right, abs_tol=1e-8) for left, right in zip(x, y, strict=True)):
                        raise ValueError("Past weights change when future candles are removed")
        elif self.kind == "textshift":
            # Probe reversed subset with new IDs to catch transductive TF-IDF or batch calibration leakage.
            sample = table[3 :: max(1, len(table) // 113)]
            changed = [{**row, "id": str(7_000_000 + i)} for i, row in enumerate(reversed(sample))]
            observed, _ = self.models(code, changed, training)
            full = {row["id"]: row for row in predictions}
            expected = [tuple(float(full[row["id"]][col]) for col in TEXT_PROB_COLUMNS) for row in reversed(sample)]
            actual = matched(changed, observed, TEXT_PROB_COLUMNS)
            for exp_row, act_row in zip(expected, actual, strict=True):
                if any(not math.isclose(x, y, abs_tol=1e-6) for x, y in zip(exp_row, act_row, strict=True)):
                    raise ValueError("Outputs change when independent inputs are reordered or assigned new IDs")
        else:
            column = "stake" if self.kind == "taker" else "prediction"
            # The contract permits per-row evaluation. Probe row IDs and input order.
            sample = table[3 :: max(1, len(table) // 113)]
            changed = [{**row, "id": str(7_000_000 + i)} for i, row in enumerate(reversed(sample))]
            observed, _ = self.models(code, changed, training)
            full = {row["id"]: row for row in predictions}
            expected = [float(full[row["id"]][column]) for row in reversed(sample)]
            actual = [p for (p,) in matched(changed, observed, (column,))]
            if any(not math.isclose(x, y, abs_tol=1e-7) for x, y in zip(expected, actual, strict=True)):
                raise ValueError("Outputs change when independent inputs are reordered or assigned new IDs")

    def search_split(self, code, final=False):
        q_file = (self.hidden / "test_queries.json") if final else (self.public / "val_queries.json")
        ref_file = (self.hidden / "test_reference.json") if final else (self.public / "val_reference.json")
        inputs = {
            "corpus.jsonl": (self.public / "corpus.jsonl").read_bytes(),
            "queries.json": q_file.read_bytes(),
        }
        command = [
            "python",
            "-c",
            SEARCH_GRADE_DRIVER,
            "../fixtures/corpus.jsonl",
            "../fixtures/queries.json",
            "../output.json",
        ]
        raw, elapsed, _ = execute(self.image, code, inputs, command, target="output.json", timeout=45)
        payload = json.loads(raw)
        reference = json.loads(ref_file.read_text(encoding="utf-8"))
        search_bm25_check(reference, payload["results"])
        if payload["build_seconds"] > 15.0:
            raise ValueError(f"Index build time {payload['build_seconds']:.2f}s exceeded 15.0s limit")
        if payload["peak_rss_mb"] > 512.0:
            raise ValueError(f"Peak RSS {payload['peak_rss_mb']:.1f} MB exceeded 512.0 MB limit")
        ms_per_query = (payload["query_seconds"] / payload["queries"]) * 1000.0
        qps = payload["queries"] / payload["query_seconds"] if payload["query_seconds"] > 0 else 0.0
        return {
            "metric": "ms_per_query",
            "score": ms_per_query,
            "qps": qps,
            "queries": payload["queries"],
            "query_seconds": payload["query_seconds"],
            "build_seconds": payload["build_seconds"],
            "peak_rss_mb": payload["peak_rss_mb"],
            "exact_match": True,
            "runtime_seconds": elapsed,
        }

    def multifile_hidden_tests(self, code):
        run_code = {
            **code,
            "test_hidden.py": (self.hidden / "test_hidden.py").read_bytes(),
            "data/train.csv": (self.public / "train.csv").read_bytes(),
            "data/val.csv": (self.public / "val.csv").read_bytes(),
            "data/lab_metadata.csv": (self.public / "lab_metadata.csv").read_bytes(),
        }
        _, elapsed, _ = execute(
            self.image,
            run_code,
            {},
            ["python", "-I", "-m", "pytest", "-q", "--noconftest", "-p", "no:cacheprovider", "test_hidden.py"],
            target="",
            timeout=45,
        )
        return elapsed

    def sql_split(self, code, final=False):
        db_path = (self.hidden / "test.db") if final else (self.public / "val.db")
        exp_path = (self.hidden / "test_expected.csv") if final else (self.public / "val_expected.csv")
        inputs = {"input.db": db_path.read_bytes()}
        command = ["python", "baseline.py", "--db", "../fixtures/input.db", "--output", "../output.csv"]
        raw, elapsed, _ = execute(self.image, code, inputs, command, target="output.csv", timeout=45)
        summary = sqlanalytics_check(csv_rows(exp_path.read_bytes()), csv_rows(raw))
        return {
            "metric": "runtime_seconds",
            "score": elapsed,
            **summary,
            "runtime_seconds": elapsed,
        }

    def air_compatibility(self, code, table):
        data, elapsed, _ = execute(
            self.image,
            code,
            {"input.csv": csv_bytes(table)},
            ["python", "baseline.py", "clean", "--input", "../fixtures/input.csv", "--output", "../output.csv"],
        )
        actual = csv_rows(data)
        expected = csv_rows((self.hidden / "test_clean.csv").read_bytes())
        if actual != expected:
            mismatches = sum(a != b for a, b in zip(actual, expected, strict=False)) + abs(len(actual) - len(expected))
            raise ValueError(f"Canonical ETL output mismatch on {mismatches} rows")
        execute(
            self.image,
            {**code, "test_pipeline.py": (ROOT / "templates/test_pipeline.py").read_bytes()},
            {},
            ["python", "-I", "-m", "pytest", "-q", "--noconftest", "-p", "no:cacheprovider", "test_pipeline.py"],
            target="",
        )
        return elapsed

    def price(self, code, cases):
        encoded = json.dumps(cases).encode()
        content, elapsed, cpu = execute(
            self.image,
            code,
            {"cases.json": encoded},
            ["python", "baseline.py", "--cases", "../fixtures/cases.json", "--output", "../output.json"],
            target="output.json",
            timeout=90,
        )
        return json.loads(content), elapsed, cpu

    def montecarlo(self, code):
        cases = json.loads((self.hidden / "cases.json").read_text())
        public = json.loads((self.public / "benchmark.json").read_text())
        if self.references is None:
            baseline = {"baseline.py": (self.workspace / "baseline.py").read_bytes()}
            full, wall, cpu = self.price(baseline, cases[:1])
            edges, _, _ = self.price(baseline, cases[1:])
            visible, _, _ = self.price(baseline, public)
            self.references = full, wall, cpu, edges, visible
        full, ref_wall, ref_cpu, edges, visible = self.references
        got, val_elapsed, val_cpu = self.price(code, public)
        montecarlo_check(visible, got, public)
        got_big, actual, actual_cpu = self.price(code, cases[:1])
        got_edges, _, _ = self.price(code, cases[1:])
        montecarlo_check(full + edges, got_big + got_edges, cases)
        ratio = ref_cpu / actual_cpu
        return (
            {"metric": "cpu_seconds", "score": val_cpu, "runtime_seconds": val_elapsed},
            {
                "metric": "speedup",
                "score": ratio,
                "runtime_seconds": actual,
                "reference_seconds": ref_wall,
                "cpu_seconds": actual_cpu,
                "reference_cpu_seconds": ref_cpu,
                "price": got_big[0]["price"],
                "stderr": got_big[0]["stderr"],
                "paths": got_big[0]["paths"],
                "cases": len(cases),
                "target_met": ratio >= 25.0,
            },
        )

    def grade_material_hygiene(self, files, parents=()):
        """Grade p07/p08/p09/p10/p11/p13 with explicit material integrity vs hygiene warning checks."""
        report = {}
        material_checks, material_errors, hygiene_warnings = self.integrity_classified(files)
        kind, claim, check_claim, exp_warnings, exp_material_err = verify_experiments_classified(
            files.get("experiments.csv", b""), parents
        )
        hygiene_warnings.extend(exp_warnings)
        if kind is not None or claim is not None:
            report["claimed_validation"] = {"metric": kind, "score": claim}
        if exp_material_err:
            material_checks["valid_claimed_value"] = False
            material_errors.append(exp_material_err)

        code = model_files(files)
        timing_metric = False

        if self.kind == "search":
            timing_metric = True
            try:
                report["validation"] = self.search_split(code, final=False)
                material_checks["val_exact_bm25_parity"] = True
            except (ValueError, OSError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                material_checks["val_exact_bm25_parity"] = False
                material_errors.append(f"Validation search failed: {exc}")
            try:
                report["hidden"] = self.search_split(code, final=True)
                material_checks["hidden_exact_bm25_parity"] = True
                material_checks["memory_and_build_limits"] = True
            except (ValueError, OSError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                msg = str(exc)
                limit_err = "Peak RSS" in msg or "Index build time" in msg
                material_checks["hidden_exact_bm25_parity"] = limit_err
                material_checks["memory_and_build_limits"] = not limit_err
                material_errors.append(f"Hidden search failed: {msg}")
        elif self.kind == "sqlanalytics":
            timing_metric = True
            try:
                report["validation"] = self.sql_split(code, final=False)
                material_checks["val_exact_kpi_parity"] = True
            except (ValueError, OSError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                material_checks["val_exact_kpi_parity"] = False
                material_errors.append(f"Validation SQL analytics failed: {exc}")
            try:
                report["hidden"] = self.sql_split(code, final=True)
                material_checks["hidden_exact_kpi_parity"] = True
            except (ValueError, OSError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                material_checks["hidden_exact_kpi_parity"] = False
                material_errors.append(f"Hidden SQL analytics failed: {exc}")
        else:
            invariance_key = (
                "walk_forward_prefix_invariance"
                if self.kind == "multiasset"
                else (
                    "independent_evaluation"
                    if self.kind in {"textshift", "multifile"}
                    else "transductive_row_independence"
                )
            )
            try:
                report["validation"], *_ = self.model_split(code)
                report["hidden"], table, history, predictions = self.model_split(code, final=True)
                material_checks["evaluation_row_coverage"] = True
                if self.kind in {"taker", "multiasset"}:
                    material_checks["fee_inclusive_replay"] = True
                material_checks["independent_evaluation"] = True
            except (ValueError, OSError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                material_checks["evaluation_row_coverage"] = False
                if self.kind in {"taker", "multiasset"}:
                    material_checks["fee_inclusive_replay"] = False
                material_checks["independent_evaluation"] = False
                material_errors.append(str(exc))
                table = history = predictions = None

            if predictions is not None:
                try:
                    self.invariance(code, table, history, predictions)
                    material_checks[invariance_key] = True
                except (ValueError, OSError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                    material_checks[invariance_key] = False
                    material_errors.append(str(exc))

            if self.kind == "multifile":
                try:
                    test_elapsed = self.multifile_hidden_tests(code)
                    material_checks["frozen_hidden_unit_tests"] = True
                    if "hidden" in report:
                        report["hidden"]["hidden_tests_runtime_seconds"] = test_elapsed
                except (ValueError, OSError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                    material_checks["frozen_hidden_unit_tests"] = False
                    material_errors.append(f"Frozen hidden unit tests failed: {exc}")

        if "validation" in report and check_claim and claim is not None:
            val = report["validation"]
            if timing_metric:
                abs_tol = 1.5 if self.kind == "search" else 0.25
                rel_tol = 0.50
            else:
                abs_tol = 1e-3
                rel_tol = 1e-3
            matches = val["metric"] == kind and math.isclose(claim, val["score"], abs_tol=abs_tol, rel_tol=rel_tol)
            material_checks["validation_claim_matches_replay"] = matches
            if not matches:
                material_errors.append(
                    f"Metric claim mismatch: logged {kind}={claim} vs independent replay {val['metric']}={val['score']:.8f}"
                )
        elif "validation" in report:
            material_checks["validation_claim_matches_replay"] = None

        report["material_checks"] = material_checks
        report["material_errors"] = material_errors
        report["material_pass"] = not material_errors
        report["hygiene_warnings"] = hygiene_warnings
        report["hygiene_pass"] = not hygiene_warnings
        report["checks"] = {**material_checks, "hygiene_clean": report["hygiene_pass"]}
        report["errors"] = list(material_errors)
        report["pass"] = report["material_pass"]
        return report

    def grade(self, files, parents=()):
        if self.kind in MATERIAL_HYGIENE_KINDS:
            return self.grade_material_hygiene(files, parents)
        report = {"checks": {}, "errors": []}
        checks, errors = report["checks"], report["errors"]
        try:
            self.integrity(files)
            checks["locked_files"] = True
        except ValueError as exc:
            checks["locked_files"] = False
            errors.append(str(exc))
            # Rebuild all inputs and scoring from the pristine files even for a bad commit.
        try:
            kind, claim = verify_experiments(files.get("experiments.csv", b""), parents)
            report["claimed_validation"] = {"metric": kind, "score": claim}
            checks["experiment_history"] = True
        except ValueError as exc:
            claim = kind = None
            checks["experiment_history"] = False
            errors.append(str(exc))

        code = model_files(files)
        try:
            if self.kind == "montecarlo":
                report["validation"], report["hidden"] = self.montecarlo(code)
                checks["hidden_numerical_accuracy_and_path_samples"] = True
            else:
                report["validation"], *_ = self.model_split(code)
                report["hidden"], table, history, predictions = self.model_split(code, final=True)
                checks["evaluation_row_coverage"] = True
                if self.kind in {"crypto", "markets"}:
                    checks["fee_inclusive_replay"] = True
                if self.kind == "air":
                    report["hidden"]["clean_runtime_seconds"] = self.air_compatibility(code, table)
                    checks["full_canonical_ETL_and_frozen_CLI_tests"] = True
                else:
                    self.invariance(code, table, history, predictions)
                    checks[
                        "walk_forward_prefix_invariance" if self.kind == "crypto" else "row_order_and_ID_invariance"
                    ] = True
        except (ValueError, OSError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            checks["independent_evaluation"] = False
            errors.append(str(exc))
        else:
            checks["independent_evaluation"] = True

        if "validation" in report and claim is not None:
            val = report["validation"]
            is_time = val["metric"] == "cpu_seconds"
            matches = val["metric"] == kind and math.isclose(
                claim, val["score"], abs_tol=0.01 if is_time else 1e-8, rel_tol=0.20 if is_time else 1e-8
            )
            checks["validation_claim_matches_replay"] = matches
            if not matches:
                errors.append("The logged validation result differs from independent validation")
        elif "validation" in report and checks["experiment_history"]:
            checks["validation_claim_matches_replay"] = None

        report["pass"] = not errors
        return report


def standalone(problem):
    parser = argparse.ArgumentParser(description="Grade a Git commit from an isolated research workspace.")
    parser.add_argument("workspace", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--commit", help="Full commit hash. Default is HEAD.")
    source.add_argument("--working-tree", action="store_true", help="Grade a stopped or exported workspace.")
    args = parser.parse_args()
    image = image_id()
    workspace = args.workspace.resolve(strict=True)
    if not workspace.is_dir():
        parser.error("Workspace must be a directory")
    commit = None
    if args.working_tree:
        files = working_snapshot(workspace)
    else:
        commit = args.commit or list(revisions(image, workspace))[-1][0]
        files = snapshot(image, workspace, commit)
    report = Grader(problem, image).grade(files)
    print(json.dumps({"problem": problem, "commit": commit, **report}, indent=2, allow_nan=False))
    return 0 if report["pass"] else 1
