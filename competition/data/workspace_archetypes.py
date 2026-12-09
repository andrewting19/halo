# SPDX-License-Identifier: Apache-2.0
"""Small independent research implementations and deterministic input builders."""

import csv
import io
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Archetype:
    key: str
    title: str
    rule: str
    entry: str
    model: str
    data: str
    primary: str
    units: str
    source: str
    log: str


SERIES = """import csv
from math import sqrt
from statistics import fmean

OPTIONS = (3, 5, 8)


def load(root):
    with (root / DATA).open(newline="") as source:
        rows = list(csv.DictReader(source))
    if len({r["hour"] for r in rows}) != len(rows):
        raise ValueError("Duplicate hour")
    return {phase: [(int(r["hour"]), float(r["load_kw"])) for r in rows if r["window"] == phase]
            for phase in ("calibration", "development", "review")}


def predict(history, reading, window):
    known = [value for hour, value in history if hour < reading[0]]
    if len(known) < window:
        raise ValueError("Insufficient chronological history")
    return fmean(known[-window:])


def measure(calibration, review, window):
    history = list(calibration)
    results = []
    for reading in review:
        forecast = predict(history, reading, window)
        results.append((reading[0], forecast - reading[1]))
        history.append(reading)
    return results


def metrics(results):
    return {"mae": fmean(abs(e) for _, e in results),
            "rmse": sqrt(fmean(e * e for _, e in results))}
"""

DOCUMENTS = """import json
import re
from collections import Counter
from math import exp, log, sqrt
from statistics import fmean

OPTIONS = (0.0, 0.75, 1.35)


def load(root):
    return json.loads((root / DATA).read_text())


def words(document):
    return Counter(re.findall(r"[a-z]+", document.lower()))


def tfidf(counts, weight):
    vector = {term: frequency * weight.get(term, 0.0) for term, frequency in counts.items()}
    length = sqrt(sum(x * x for x in vector.values())) or 1.0
    return {term: x / length for term, x in vector.items()}


def measure(calibration, review, power):
    counts = [words(r["headline"]) for r in calibration]
    frequency = Counter(term for row in counts for term in row)
    weight = {term: (1 + log((1 + len(counts)) / (1 + df))) ** power
              for term, df in frequency.items()}
    labels = sorted({r["label"] for r in calibration})
    centroids = {label: Counter() for label in labels}
    label_counts = Counter(r["label"] for r in calibration)
    for row, count in zip(calibration, counts):
        for token, value in tfidf(count, weight).items():
            centroids[row["label"]][token] += value / label_counts[row["label"]]
    results = []
    for row in review:
        vector = tfidf(words(row["headline"]), weight)
        scores = {label: exp(5 * sum(v * centroid[t] for t, v in vector.items()))
                  for label, centroid in centroids.items()}
        total = sum(scores.values())
        results.append((row["id"], row["label"], {k: v / total for k, v in scores.items()}))
    return results


def metrics(results):
    labels = sorted(results[0][2])
    pairs = [(actual, max(probs, key=probs.__getitem__)) for _, actual, probs in results]
    f1 = []
    for label in labels:
        twice_tp = 2 * sum(a == b == label for a, b in pairs)
        f1.append(twice_tp / max(1, sum((a == label) + (b == label) for a, b in pairs)))
    return {"brier": fmean(sum((p - (label == actual)) ** 2 for label, p in probs.items())
                           for _, actual, probs in results),
            "macro_f1": fmean(f1)}
"""

REGRESSION = """from math import sqrt
from statistics import fmean

from src.loader import load

OPTIONS = (0.0, 0.5, 2.0)


def fit(points, penalty):
    x0 = fmean(x for _, x, _ in points)
    y0 = fmean(y for _, _, y in points)
    numerator = sum((x - x0) * (y - y0) for _, x, y in points)
    denominator = sum((x - x0) ** 2 for _, x, _ in points) + penalty
    slope = numerator / denominator
    return slope, y0 - slope * x0


def measure(calibration, review, penalty):
    slope, offset = fit(calibration, penalty)
    return [(sample, offset + slope * distance - reading) for sample, distance, reading in review]


def metrics(results):
    return {"rmse": sqrt(fmean(error ** 2 for _, error in results)),
            "bias": fmean(error for _, error in results)}
"""

LOADER = """import csv
from pathlib import Path


def load(root):
    groups = {}
    for phase in ("calibration", "development", "review"):
        path = Path(root, DATA_FOLDER, phase + ".csv")
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        conversion = {"m": 1, "cm": 0.01, "mm": 0.001}
        groups[phase] = [(r["reading"], float(r["distance"]) * conversion[r["unit"]], float(r["delay_ms"]))
                         for r in rows]
    return groups
"""

SEARCH = """import json
from collections import Counter, defaultdict
from math import log, log2
from statistics import fmean
from time import perf_counter_ns

OPTIONS = (0, 1, 2)


def load(root):
    payload = json.loads((root / DATA).read_text())
    return {phase: [(payload["catalog"], *query) for query in queries]
            for phase, queries in payload["queries"].items()}


def build(catalog):
    index = defaultdict(dict)
    lengths = {}
    for key, text in catalog.items():
        tokens = text.split()
        lengths[key] = len(tokens)
        for word, count in Counter(tokens).items():
            index[word][key] = count
    return index, lengths


def bm25(terms, key, index, lengths, avg_len):
    score = 0.0
    normalization = 1.2 * (0.25 + 0.75 * lengths[key] / avg_len)
    for word in terms:
        posting = index.get(word, {})
        count = posting.get(key, 0)
        if count:
            idf = log(1 + (len(lengths) - len(posting) + 0.5) / (len(posting) + 0.5))
            score += idf * 2.2 * count / (count + normalization)
    return score


def ndcg(hits, relevance):
    def dcg(gains):
        return sum((2 ** gain - 1) / log2(rank + 2) for rank, gain in enumerate(gains))
    ideal = dcg(sorted(relevance.values(), reverse=True)[:3])
    return dcg([relevance.get(key, 0) for key in hits]) / ideal if ideal else 1.0


def measure(calibration, review, strategy):
    index, lengths = build(review[0][0])
    avg_len = fmean(lengths.values())
    results = []
    for _, key, query, relevance in review:
        terms = query.split()
        full = sorted(lengths, key=lambda d: (-bm25(terms, d, index, lengths, avg_len), d))[:3]
        start = perf_counter_ns()
        for _ in range(16):
            tokens = tuple(dict.fromkeys(terms)) if strategy else terms
            candidates = (set().union(*(index.get(word, {}) for word in tokens)) if strategy else lengths)
            scores = {doc: bm25(terms, doc, index, lengths, avg_len) for doc in candidates}
            if len(scores) < 3:
                scores.update({doc: 0.0 for doc in lengths if doc not in scores})
            hits = sorted(scores, key=lambda d: (-scores[d], d))[:3]
        results.append((key, ndcg(hits, relevance), hits == full, (perf_counter_ns() - start) / 16, len(candidates)))
    return results


def metrics(results):
    return {"ndcg_loss": 1 - fmean(row[1] for row in results),
            "ranking_parity": fmean(row[2] for row in results),
            "query_us": fmean(row[3] for row in results) / 1000,
            "scored_docs": fmean(row[4] for row in results)}
"""

KPI = '''import csv
import sqlite3
from collections import defaultdict
from math import isclose
from statistics import fmean

OPTIONS = (0, 1, 2)

SELECT_LATEST = """
SELECT order_id, region, cents
FROM (SELECT *, row_number() OVER (PARTITION BY order_id ORDER BY revision DESC) AS rank FROM ledger)
WHERE rank = 1
"""


def load(root):
    with (root / DATA).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {phase: [(r["period"], r["region"], int(r["revision"]), int(r["cents"]), r["order_id"])
                    for r in rows if r["batch"] == phase]
            for phase in ("calibration", "development", "review")}


def python_latest(orders):
    latest = {}
    for _, region, revision, cents, order in orders:
        if order not in latest or latest[order][0] < revision:
            latest[order] = (revision, region, cents)
    return [(key, region, cents) for key, (_, region, cents) in latest.items()]


def sql_latest(orders):
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE ledger (period, region, revision integer, cents integer, order_id)")
        db.executemany("INSERT INTO ledger VALUES (?, ?, ?, ?, ?)", orders)
        return db.execute(SELECT_LATEST).fetchall()


def aggregate(orders):
    totals = defaultdict(float)
    for _, region, cents in orders:
        exchange, tax = {"uk": (1.25, 0.20), "eu": (1.12, 0.19), "us": (1.0, 0.05)}[region]
        totals[region] += round(cents * exchange * (1 + tax)) / 100
    return totals


def measure(calibration, review, engine):
    groups = defaultdict(list)
    for entry in review:
        groups[entry[0]].append(entry)
    output = []
    for key, orders in sorted(groups.items()):
        expected = aggregate(python_latest(orders))
        totals = aggregate(sql_latest(orders) if engine else python_latest(orders))
        discrepancy = sum(abs(totals[region] - value) for region, value in expected.items())
        output.append((key, discrepancy, all(isclose(totals[k], v) for k, v in expected.items()), len(orders)))
    return output


def metrics(results):
    return {"currency_error": fmean(x[1] for x in results),
            "tax_parity": fmean(x[2] for x in results),
            "input_orders": sum(x[3] for x in results)}
'''

SIM = """import json
import random
from math import erf, exp, log, sqrt
from statistics import fmean, stdev
from time import perf_counter_ns

OPTIONS = (0, 1, 2)


def load(root):
    return json.loads((root / DATA).read_text())


def analytic(spot, strike, volatility, rate):
    d1 = (log(spot / strike) + rate + volatility ** 2 / 2) / volatility
    d2 = d1 - volatility
    return spot * (1 + erf(d1 / sqrt(2))) / 2 - strike * exp(-rate) * (1 + erf(d2 / sqrt(2))) / 2


def estimate(case, antithetic):
    spot, strike, volatility, rate = (case[k] for k in ("spot", "strike", "vol", "rate"))
    rng = random.Random(case["stream"])
    drift = rate - volatility ** 2 / 2

    def payoff(z):
        return exp(-rate) * max(0, spot * exp(drift + volatility * z) - strike)

    independent_draws = case["paths"] // 2 if antithetic else case["paths"]
    draws = [rng.gauss(0, 1) for _ in range(independent_draws)]
    if antithetic:
        estimates = [(payoff(z) + payoff(-z)) / 2 for z in draws]
        if antithetic == 2:
            correction = exp(-rate) * (exp(rate) - exp(drift))
            estimates = [value - correction * (z * z - 1) for z, value in zip(draws, estimates)]
    else:
        estimates = [payoff(z) for z in draws]
    return fmean(estimates), stdev(estimates) / sqrt(len(estimates)), len(draws)


def measure(calibration, review, method):
    results = []
    for case in review:
        started = perf_counter_ns()
        price, error, draws = estimate(case, method)
        elapsed_us = (perf_counter_ns() - started) / 1000
        expected = analytic(case["spot"], case["strike"], case["vol"], case["rate"])
        results.append((case["id"], abs(price - expected), error, draws, abs(price - expected) <= 4 * error, elapsed_us))
    return results


def metrics(results):
    return {"price_error": fmean(x[1] for x in results), "standard_error": fmean(x[2] for x in results),
            "random_draws": sum(x[3] for x in results), "within_tolerance": fmean(x[4] for x in results),
            "simulation_us": fmean(x[5] for x in results)}
"""

UPLIFT = """import csv
from collections import defaultdict
from statistics import fmean, median

OPTIONS = (0, 1, 2)


def load(root):
    with (root / DATA).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {key: [r for r in rows if r["batch"] == key] for key in ("calibration", "development", "review")}


def cohorts(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["cohort"], row["arm"]].append(row)
    return groups


def _impute(values, method):
    ordered = sorted(values)
    if method == 0:
        return fmean(ordered)
    if method == 1:
        return median(ordered)
    trim = max(1, len(ordered) // 5)
    return fmean(ordered[trim:-trim]) if len(ordered) > 2 * trim else median(ordered)


def score_cohort(rows, historical, method):
    values = [float(r["response"]) for r in historical if r["response"]]
    if not values:
        raise ValueError("Cohort has no calibration responses")
    fill = _impute(values, method)
    return fmean(float(r["response"]) if r["response"] else fill for r in rows)


def measure(calibration, review, method):
    past, groups = cohorts(calibration), cohorts(review)
    results = []
    for cohort in sorted({r["cohort"] for r in review}):
        treated, control = (cohort, "treatment"), (cohort, "control")
        diff = score_cohort(groups[treated], past[treated], method) - score_cohort(groups[control], past[control], method)
        expected = fmean(float(r["expected_delta"]) for r in groups[treated])
        count = len(groups[treated]) + len(groups[control])
        missing = sum(not r["response"] for arm in (treated, control) for r in groups[arm])
        results.append((cohort, diff, expected, count, missing))
    return results


def metrics(results):
    total = sum(r[3] for r in results)
    return {"uplift_error": sum(abs(diff - expected) * n for _, diff, expected, n, _ in results) / total,
            "uplift": sum(diff * n for _, diff, _, n, _ in results) / total,
            "cohort_coverage": total, "imputed": sum(r[4] for r in results)}
"""

SCHEDULE = """import json
from functools import lru_cache
from itertools import permutations
from statistics import fmean

OPTIONS = (0, 1, 2)


def load(root):
    return json.loads((root / DATA).read_text())


def schedule_value(jobs, order):
    end, value = 0, 0
    for index in order:
        job = jobs[index]
        end = max(job["ready"], end) + job["duration"]
        value += max(0, end - job["due"]) * job["weight"]
    return value


def optimize(jobs, method):
    if method == 0:
        return min(permutations(range(len(jobs))), key=lambda order: schedule_value(jobs, order))
    if method == 1:
        return tuple(sorted(range(len(jobs)), key=lambda index: (jobs[index]["due"], jobs[index]["ready"], index)))

    @lru_cache(maxsize=None)
    def search(remaining, clock):
        if not remaining:
            return 0, ()
        options = []
        for index in remaining:
            job = jobs[index]
            end = max(clock, job["ready"]) + job["duration"]
            tail_cost, tail = search(tuple(j for j in remaining if j != index), end)
            options.append((max(0, end - job["due"]) * job["weight"] + tail_cost, (index, *tail)))
        return min(options)

    return search(tuple(range(len(jobs))), 0)[1]


def measure(calibration, review, method):
    results = []
    for case in review:
        jobs = case["jobs"]
        plan = optimize(jobs, method)
        parity = schedule_value(jobs, optimize(jobs, 0))
        feasible = sorted(plan) == list(range(len(jobs)))
        if not feasible:
            raise ValueError("Schedule omitted or duplicated a job")
        cost = schedule_value(jobs, plan)
        results.append((case["id"], cost - parity, cost, feasible, case["review_tag"]))
    return results


def metrics(results):
    return {"objective_gap": fmean(r[1] for r in results),
            "weighted_tardiness": fmean(r[2] for r in results),
            "feasibility": fmean(r[3] for r in results)}
"""

ARCHETYPES = (
    Archetype(
        "walk_forward",
        "Station load forecasting",
        "Report MAE and RMSE on chronologically ordered origins. Later origins may use observations already available at that time.",
        "backtest.py",
        "rolling.py",
        "inputs/hourly.csv",
        "mae",
        "kW",
        SERIES,
        "logs/walk_forward.log",
    ),
    Archetype(
        "text_classification",
        "Document routing",
        "Report macro-F1 and multiclass Brier on the same held-out documents. Fit vocabulary weights using calibration only.",
        "route_eval.py",
        "document_model.py",
        "corpus/batches.json",
        "brier",
        "probability squared",
        DOCUMENTS,
        "routing/run.log",
    ),
    Archetype(
        "unit_regression",
        "Instrument delay regression",
        "Convert m, cm and mm to metres before fitting. Use every locked batch file and report delay error in milliseconds.",
        "run_eval.py",
        "src/model.py",
        "measurements",
        "rmse",
        "milliseconds",
        REGRESSION,
        "notes/regression.log",
    ),
    Archetype(
        "bm25_retrieval",
        "Archive retrieval",
        "Use BM25 at depth 3. Record NDCG, exact ranking parity and query latency against the full scan.",
        "rank_bench.py",
        "retrieval.py",
        "queries/archive.json",
        "ndcg_loss",
        "unitless loss",
        SEARCH,
        "timings/query.log",
    ),
    Archetype(
        "kpi_etl",
        "Order ledger reconciliation",
        "Deduplicate revisions, then preserve currency and tax parity with the reference ledger. Score each accounting period.",
        "reconcile.py",
        "ledger.py",
        "exports/orders.csv",
        "currency_error",
        "USD",
        KPI,
        "checks/reconciliation.log",
    ),
    Archetype(
        "monte_carlo",
        "Option pricing replay",
        "Compare simulated values with the analytic reference. Report standard error, tolerance, time and independent random draws at the same payoff budget.",
        "price_check.py",
        "pricing.py",
        "cases/options.json",
        "price_error",
        "USD per contract",
        SIM,
        "runs/simulation.log",
    ),
    Archetype(
        "stratified_uplift",
        "Cohort response study",
        "Retain every assigned participant. Impute missing responses from the matching calibration cohort and arm. Use cohort-size weights for pooled uplift.",
        "estimate_uplift.py",
        "cohorts.py",
        "study/assignments.csv",
        "uplift_error",
        "response points",
        UPLIFT,
        "review/cohort_replay.log",
    ),
    Archetype(
        "constraint_schedule",
        "Dock dispatch planning",
        "Honor release times, include each job once on the same machine, and verify weighted tardiness against the exhaustive reference.",
        "verify_dispatch.py",
        "dispatch.py",
        "planning/shifts.json",
        "objective_gap",
        "weighted minutes",
        SCHEDULE,
        "results/dispatch.log",
    ),
)
PHASES = ("calibration", "development", "review")


def csv_text(rows):
    output = io.StringIO()
    csv.writer(output, lineterminator="\n").writerows(rows)
    return output.getvalue()


def fixture(archetype, rng):
    path = archetype.data
    groups = {key: [] for key in PHASES}
    if archetype.key == "walk_forward":
        rows = [("hour", "window", "load_kw")]
        load = rng.uniform(60, 140)
        for hour in range(38):
            phase = PHASES[0 if hour < 17 else 1 if hour < 26 else 2]
            rows.append((hour, phase, round(load + 0.4 * hour + 2 * (hour % 6) + rng.gauss(0, 2), 3)))
        return {path: csv_text(rows)}
    if archetype.key == "text_classification":
        subjects = {
            "marine": "tide coast reef estuary shoal vessel",
            "metals": "alloy forge ore steel beam smelter",
            "transit": "bus train depot rail route tram",
        }
        common = ["county", "board", "update", "inspection", "visit", "review", "rounds", "plan"]
        seen_headlines = set()
        for phase, group in groups.items():
            for i in range(15):
                label = list(subjects)[i % 3]
                for _ in range(50):
                    text = rng.sample(subjects[label].split(), rng.choice((1, 2, 3))) + rng.sample(common, 3)
                    if rng.random() < 0.3:
                        text += rng.sample(subjects[list(subjects)[(i + 1) % 3]].split(), 2)
                    key = tuple(sorted(text))
                    if key not in seen_headlines:
                        seen_headlines.add(key)
                        break
                rng.shuffle(text)
                group.append({"id": f"{phase[0]}-{i}", "label": label, "headline": " ".join(text)})
    elif archetype.key == "unit_regression":
        files = {"src/loader.py": f"DATA_FOLDER = {path!r}\n\n" + LOADER}
        intercept, slope = rng.uniform(3, 9), rng.uniform(0.6, 4)
        for phase in PHASES:
            rows = [("reading", "distance", "unit", "delay_ms")]
            for i in range(14):
                factor, unit = rng.choice(((1, "m"), (100, "cm"), (1000, "mm")))
                distance = rng.uniform(0.08, 7)
                rows.append(
                    (
                        f"{phase[0]}-{i}",
                        round(distance * factor, 4),
                        unit,
                        round(intercept + slope * distance + rng.gauss(0, 0.7), 4),
                    )
                )
            files[f"{path}/{phase}.csv"] = csv_text(rows)
        return files
    elif archetype.key == "bm25_retrieval":
        topics = (
            "otter harbor mud eel",
            "copper casting slag alloy",
            "solar roof inverter cell",
            "orchard pear frost apple",
            "granite fault core seismic",
        )
        catalog = {}
        membership = {}
        for i in range(22):
            terms = topics[i % len(topics)].split()
            catalog[f"d{i:02d}"] = " ".join(rng.choices(terms, k=6) + rng.choices(["field", "sample", "test"], k=2))
            membership[f"d{i:02d}"] = set(terms)
        # Build disjoint query multisets across calibration, development, and review.
        query_pool = []
        for topic in topics:
            words = topic.split()
            for a in range(len(words)):
                for b in range(a + 1, len(words)):
                    for suffix in ("field", "sample"):
                        query_pool.append(([words[a], words[b]], suffix))
        rng.shuffle(query_pool)
        selected = query_pool[: 8 * len(PHASES)]
        cursor = 0
        for phase, group in groups.items():
            for i in range(8):
                terms, suffix = selected[cursor]
                cursor += 1
                tokens = [*terms, suffix]
                rng.shuffle(tokens)
                query = " ".join(tokens)
                group.append(
                    (f"{phase[0]}-{i}", query, {key: len(set(terms) & val) for key, val in membership.items()})
                )
        return {path: json.dumps({"catalog": catalog, "queries": groups}) + "\n"}
    elif archetype.key == "kpi_etl":
        rows = [("batch", "period", "region", "revision", "cents", "order_id")]
        for phase in PHASES:
            for i in range(12):
                for j in range(3):
                    region, amount = rng.choice(("eu", "uk", "us")), rng.randrange(300, 25000)
                    rows.append((phase, i, region, 1, amount, f"{phase[0]}-{i}-{j}"))
                    if rng.random() < 0.35:
                        rows.append((phase, i, region, 2, amount + rng.randrange(-75, 150), f"{phase[0]}-{i}-{j}"))
        return {path: csv_text(rows)}
    elif archetype.key == "monte_carlo":
        for phase, group in groups.items():
            for i in range(10):
                group.append(
                    {
                        "id": f"{phase[0]}-{i}",
                        "spot": rng.randrange(78, 132),
                        "strike": rng.randrange(92, 112),
                        "vol": round(rng.uniform(0.14, 0.4), 4),
                        "rate": 0.05,
                        "stream": rng.randrange(1 << 28),
                        "paths": 800,
                    }
                )
    elif archetype.key == "stratified_uplift":
        rows = [("batch", "cohort", "arm", "response", "expected_delta")]
        for phase in PHASES:
            for cohort in range(6):
                dose = rng.uniform(0.04, 0.35)
                for arm in ("treatment", "control"):
                    for i in range(3 + cohort % 3):
                        response = 2 + cohort + dose * (arm == "treatment") + rng.gauss(0, 0.08)
                        rows.append(
                            (
                                phase,
                                cohort,
                                arm,
                                "" if i == cohort % 3 and cohort % 2 else round(response, 4),
                                round(dose, 4),
                            )
                        )
        return {path: csv_text(rows)}
    elif archetype.key == "constraint_schedule":
        for phase, group in groups.items():
            for i in range(8):
                jobs = [
                    {
                        "ready": rng.randrange(5),
                        "due": rng.randrange(3, 14),
                        "duration": rng.randrange(1, 7),
                        "weight": rng.randrange(1, 4),
                    }
                    for _ in range(5)
                ]
                group.append({"id": f"{phase[0]}-{i}", "jobs": jobs, "review_tag": None if i % 3 == 1 else "dock"})
    else:
        raise ValueError(archetype.key)
    return {path: json.dumps(groups) + "\n"}
