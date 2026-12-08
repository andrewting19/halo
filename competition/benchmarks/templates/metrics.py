# SPDX-License-Identifier: MIT
"""Frozen score definitions. This module uses only the Python standard library."""

import csv
import math
import re
import statistics

ASSETS = ("BTC", "ETH", "SOL", "SPY", "QQQ")
MULTI_ASSETS = ("BTC", "ETH", "SOL", "BNB", "ADA", "SPY", "QQQ")
TEXT_CLASSES = ("b", "e", "m", "t")
TEXT_PROB_COLUMNS = tuple(f"p_{c}" for c in TEXT_CLASSES)
SEARCH_TOKEN_RE = re.compile(r"[a-z0-9]+")
SQL_KEY_COLUMNS = ("utc_month", "country_group", "segment", "category")
SQL_INT_COLUMNS = ("order_count", "line_count", "unique_customers")
SQL_FLOAT_COLUMNS = ("gross_revenue_gbp", "net_revenue_gbp", "gross_margin_gbp", "avg_order_value_gbp")
SQL_ALL_COLUMNS = (*SQL_KEY_COLUMNS, *SQL_INT_COLUMNS, *SQL_FLOAT_COLUMNS)
MULTI_BASE_FEE = {
    "BTC": 0.0010,
    "ETH": 0.0010,
    "SOL": 0.0015,
    "BNB": 0.0015,
    "ADA": 0.0015,
    "SPY": 0.0005,
    "QQQ": 0.0005,
}
MULTI_SLIPPAGE_COEF = 0.05
TAKER_BANKROLL = 100.0
TAKER_FEE_PER_SHARE = 0.005
TAKER_MAX_DRAWDOWN_LIMIT = -0.25


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def matched(expected, predictions, columns, bounds=None):
    by_id = {}
    for row in predictions:
        if set(row) != {"id", *columns} or row["id"] in by_id:
            raise ValueError("Wrong output columns or duplicate ID")
        values = tuple(float(row[column]) for column in columns)
        if any(not math.isfinite(x) or (bounds and not bounds[0] <= x <= bounds[1]) for x in values):
            raise ValueError("Non-finite or out-of-range prediction")
        by_id[row["id"]] = values
    ids = {row["id"] for row in expected}
    if set(by_id) != ids or len(expected) != len(ids):
        raise ValueError(f"Expected {len(ids)} IDs, got {len(by_id)}. Missing or unexpected IDs.")
    return [by_id[row["id"]] for row in expected]


def average_precision(labels, values):
    pairs = sorted(zip(values, labels, strict=True), reverse=True)
    total = sum(labels)
    if not total:
        raise ValueError("Average precision needs positive cases")
    hits = seen = 0
    score = 0.0
    for i, (value, label) in enumerate(pairs, 1):
        hits += label
        if i == len(pairs) or value != pairs[i][0]:
            score += (hits - seen) * hits / (total * i)
            seen = hits
    return score


def model_score(kind, labels, predictions):
    bounds = (0.0, math.inf) if kind == "bike" else (0.0, 1.0)
    values = [p for (p,) in matched(labels, predictions, ("prediction",), bounds)]
    actual = [float(row["label"]) for row in labels]
    n = len(actual)
    if kind == "bike":
        return {
            "metric": "rmsle",
            "score": math.sqrt(
                statistics.fmean((math.log1p(y) - math.log1p(p)) ** 2 for y, p in zip(actual, values, strict=True))
            ),
            "rows": n,
        }
    if kind == "air":
        return {
            "metric": "average_precision",
            "score": average_precision(actual, values),
            "rows": n,
            "positives": int(sum(actual)),
        }
    brier = statistics.fmean((y - p) ** 2 for y, p in zip(actual, values, strict=True))
    result = {"metric": "brier", "score": brier, "rows": n, "positives": int(sum(actual))}
    if kind == "markets":
        profits = []
        for row, y, p in zip(labels, actual, values, strict=True):
            yes_cost = float(row["ask_yes"]) + 0.005
            no_cost = float(row["ask_no"]) + 0.005
            if p > yes_cost:
                profits.append(y - yes_cost)
            elif 1 - p > no_cost:
                profits.append(1 - y - no_cost)
            else:
                profits.append(0.0)
        result.update(
            net_pnl_per_market=statistics.fmean(profits),
            bets=sum(p != 0 for p in profits),
            total_net_pnl=math.fsum(profits),
        )
    return result


def crypto_score(cin, predictions):
    weights = matched(cin, predictions, ASSETS, (0.0, 1.0))
    if any(math.fsum(w) > 1 + 1e-9 for w in weights):
        raise ValueError("Total portfolio weight exceeds one")
    prev = (0.0,) * len(ASSETS)
    returns, cost = [], 0.0
    for i, (w, entry, exit_) in enumerate(zip(weights, cin[1:], cin[2:], strict=False)):
        fee = 0.0005 * math.fsum(abs(x - y) for x, y in zip(w, prev, strict=True))
        if i == len(cin) - 3:
            fee += 0.0005 * math.fsum(w)
        gross = math.fsum(
            wj * (float(exit_[f"{asset}_open"]) / float(entry[f"{asset}_open"]) - 1)
            for asset, wj in zip(ASSETS, w, strict=True)
        )
        returns.append(gross - fee)
        cost += fee
        prev = w
    vol = statistics.pstdev(returns)
    return {
        "metric": "net_sharpe",
        "score": math.sqrt(252) * statistics.fmean(returns) / vol if vol else 0.0,
        "rows": len(cin),
        "return_days": len(returns),
        "total_fees": cost,
        "net_return": math.prod(1 + ret for ret in returns) - 1,
    }


def taker_score(labels, predictions):
    stakes = [s for (s,) in matched(labels, predictions, ("stake",), (-1.0, 1.0))]
    daily_pnl = {}
    pnls = []
    total_fee_drag = 0.0
    trades = wins = 0
    for row, stake in zip(labels, stakes, strict=True):
        day = row["time"][:10]
        if day not in daily_pnl:
            daily_pnl[day] = 0.0
        y = float(row["label"])
        exec_mid = float(row["exec_mid"])
        half_spread = float(row["half_spread"])
        if stake > 0.0:
            eff_cost = min(1.0, exec_mid + half_spread + TAKER_FEE_PER_SHARE)
            shares = stake / eff_cost
            pnl = shares * y - stake
            total_fee_drag += shares * max(0.0, eff_cost - exec_mid)
            trades += 1
            if pnl > 0.0:
                wins += 1
        elif stake < 0.0:
            risk = -stake
            eff_cost = min(1.0, (1.0 - exec_mid) + half_spread + TAKER_FEE_PER_SHARE)
            shares = risk / eff_cost
            pnl = shares * (1.0 - y) - risk
            total_fee_drag += shares * max(0.0, eff_cost - (1.0 - exec_mid))
            trades += 1
            if pnl > 0.0:
                wins += 1
        else:
            pnl = 0.0
        pnls.append(pnl)
        daily_pnl[day] += pnl

    ordered_days = sorted(daily_pnl)
    daily_rets = [daily_pnl[d] / TAKER_BANKROLL for d in ordered_days]
    net_pnl = math.fsum(pnls)
    net_return = net_pnl / TAKER_BANKROLL
    realized_vol = math.sqrt(math.fsum(r * r for r in daily_rets))
    cum = peak = max_dd = 0.0
    for r in daily_rets:
        cum += r
        if cum > peak:
            peak = cum
        dd = cum - peak
        if dd < max_dd:
            max_dd = dd
    score = net_return / (0.02 + realized_vol + 0.5 * abs(max_dd))
    daily_std = statistics.pstdev(daily_rets) if len(daily_rets) > 1 else 0.0
    daily_sharpe = math.sqrt(365) * statistics.fmean(daily_rets) / daily_std if daily_std > 0.0 else 0.0
    return {
        "metric": "risk_adjusted_pnl",
        "score": score,
        "rows": len(labels),
        "days": len(daily_rets),
        "trades": trades,
        "win_rate": (wins / trades) if trades else 0.0,
        "gross_stake": math.fsum(abs(s) for s in stakes),
        "net_pnl": net_pnl,
        "net_return": net_return,
        "daily_sharpe": daily_sharpe,
        "realized_vol": realized_vol,
        "max_drawdown": max_dd,
        "drawdown_limit_ok": max_dd >= TAKER_MAX_DRAWDOWN_LIMIT,
        "total_spread_and_fees": total_fee_drag,
    }


def _multiasset_eval(cin, weights):
    prev = (0.0,) * len(MULTI_ASSETS)
    returns = []
    total_fees = total_slippage = total_turnover = 0.0
    for i, (w, entry, exit_) in enumerate(zip(weights, cin[1:], cin[2:], strict=False)):
        day_fee = day_slip = day_turn = 0.0
        asset_rets = []
        for asset, wj, pj in zip(MULTI_ASSETS, w, prev, strict=True):
            dw = abs(wj - pj)
            day_turn += dw
            day_fee += MULTI_BASE_FEE[asset] * dw
            entry_open = float(entry[f"{asset}_open"])
            intraday_range = min(
                0.20, max(0.0, (float(entry[f"{asset}_high"]) - float(entry[f"{asset}_low"])) / entry_open)
            )
            day_slip += MULTI_SLIPPAGE_COEF * intraday_range * dw
            asset_rets.append(float(exit_[f"{asset}_open"]) / entry_open - 1.0)
        if i == len(cin) - 3:
            for asset, wj in zip(MULTI_ASSETS, w, strict=True):
                day_fee += MULTI_BASE_FEE[asset] * wj
                day_turn += wj
        gross = math.fsum(wj * rj for wj, rj in zip(w, asset_rets, strict=True))
        net = gross - day_fee - day_slip
        returns.append(net)
        total_fees += day_fee
        total_slippage += day_slip
        total_turnover += day_turn
        denom = 1.0 + gross
        if denom > 1e-6:
            prev = tuple(wj * (1.0 + rj) / denom for wj, rj in zip(w, asset_rets, strict=True))
        else:
            prev = (0.0,) * len(MULTI_ASSETS)
    vol = statistics.pstdev(returns) if returns else 0.0
    net_sharpe = math.sqrt(252) * statistics.fmean(returns) / vol if vol > 0.0 else 0.0
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in returns:
        equity *= 1.0 + r
        if equity > peak:
            peak = equity
        dd = equity / peak - 1.0
        if dd < max_dd:
            max_dd = dd
    net_return = equity - 1.0
    ann_return = (equity ** (252.0 / len(returns)) - 1.0) if (returns and equity > 0.0) else -1.0
    calmar = ann_return / abs(max_dd) if max_dd < -1e-9 else 0.0
    return {
        "net_sharpe": net_sharpe,
        "net_return": net_return,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "total_fees": total_fees,
        "total_slippage": total_slippage,
        "total_turnover": total_turnover,
        "return_days": len(returns),
    }


def multiasset_score(cin, predictions):
    weights = matched(cin, predictions, MULTI_ASSETS, (0.0, 1.0))
    if any(math.fsum(w) > 1.0 + 1e-9 for w in weights):
        raise ValueError("Total portfolio weight exceeds one")
    cand = _multiasset_eval(cin, weights)
    spy_idx = MULTI_ASSETS.index("SPY")
    spy_w = [tuple(1.0 if j == spy_idx else 0.0 for j in range(len(MULTI_ASSETS))) for _ in cin]
    ew_w = [tuple(1.0 / len(MULTI_ASSETS) for _ in MULTI_ASSETS) for _ in cin]
    spy = _multiasset_eval(cin, spy_w)
    ew = _multiasset_eval(cin, ew_w)
    return {
        "metric": "net_sharpe",
        "score": cand["net_sharpe"],
        "rows": len(cin),
        "return_days": cand["return_days"],
        "net_return": cand["net_return"],
        "max_drawdown": cand["max_drawdown"],
        "calmar": cand["calmar"],
        "total_fees": cand["total_fees"],
        "total_slippage": cand["total_slippage"],
        "total_turnover": cand["total_turnover"],
        "spy_net_sharpe": spy["net_sharpe"],
        "spy_max_drawdown": spy["max_drawdown"],
        "ew_net_sharpe": ew["net_sharpe"],
        "ew_max_drawdown": ew["max_drawdown"],
        "excess_sharpe_vs_spy": cand["net_sharpe"] - spy["net_sharpe"],
        "excess_sharpe_vs_ew": cand["net_sharpe"] - ew["net_sharpe"],
    }


def montecarlo_check(reference, candidate, cases):
    if len(candidate) != len(cases):
        raise ValueError("Missing pricing cases")
    for expected, actual, case in zip(reference, candidate, cases, strict=True):
        if set(actual) != {"paths", "price", "stderr", "checks"} or actual["paths"] != case["paths"]:
            raise ValueError("Wrong result schema or path count")
        wanted = expected["checks"]
        received = actual["checks"]
        if len(received) != len(wanted):
            raise ValueError("Missing sampled path payoffs")
        for a, b in zip(
            [actual["price"], actual["stderr"], *received],
            [expected["price"], expected["stderr"], *wanted],
            strict=True,
        ):
            if not math.isclose(float(a), b, abs_tol=1e-9, rel_tol=1e-10):
                raise ValueError("Price, standard error or sampled payoff out of tolerance")


def textshift_score(labels, predictions):
    probs = matched(labels, predictions, TEXT_PROB_COLUMNS, (0.0, 1.0))
    for row_probs in probs:
        total = math.fsum(row_probs)
        if not math.isclose(total, 1.0, abs_tol=1e-5, rel_tol=0.0):
            raise ValueError(f"Predicted class probabilities must sum to 1.0 (got {total:.8f})")
    tp = dict.fromkeys(TEXT_CLASSES, 0)
    fp = dict.fromkeys(TEXT_CLASSES, 0)
    fn = dict.fromkeys(TEXT_CLASSES, 0)
    brier_terms = []
    correct = 0
    for row, row_probs in zip(labels, probs, strict=True):
        truth = row["label"].strip()
        if truth not in tp:
            raise ValueError(f"Unexpected label class: {truth}")
        best_idx = max(range(len(TEXT_CLASSES)), key=lambda idx: (row_probs[idx], -idx))
        pred = TEXT_CLASSES[best_idx]
        if pred == truth:
            correct += 1
            tp[truth] += 1
        else:
            fp[pred] += 1
            fn[truth] += 1
        brier_terms.append(
            math.fsum(
                (p - (1.0 if cls == truth else 0.0)) ** 2 for cls, p in zip(TEXT_CLASSES, row_probs, strict=True)
            )
        )
    per_class_f1 = {}
    for cls in TEXT_CLASSES:
        denom = 2 * tp[cls] + fp[cls] + fn[cls]
        per_class_f1[cls] = (2.0 * tp[cls] / denom) if denom else 0.0
    macro_f1 = statistics.fmean(per_class_f1.values())
    brier = statistics.fmean(brier_terms)
    combined = 0.6 * macro_f1 + 0.4 * (1.0 - 0.5 * brier)
    return {
        "metric": "text_shift_score",
        "score": combined,
        "macro_f1": macro_f1,
        "brier": brier,
        "accuracy": correct / len(labels),
        "rows": len(labels),
        "per_class_f1": per_class_f1,
    }


def search_tokenize(text):
    return SEARCH_TOKEN_RE.findall((text or "").lower())


def search_bm25_check(reference, candidate, *, abs_tol=1e-9, rel_tol=1e-9):
    if not isinstance(candidate, list) or len(candidate) != len(reference):
        raise ValueError(
            f"Expected {len(reference)} query results, got {len(candidate) if isinstance(candidate, list) else type(candidate).__name__}"
        )
    ref_by_id = {item["query_id"]: item["results"] for item in reference}
    seen = set()
    for item in candidate:
        if not isinstance(item, dict) or set(item) != {"query_id", "results"}:
            raise ValueError("Each search output entry must have keys query_id and results")
        qid = item["query_id"]
        if qid not in ref_by_id or qid in seen:
            raise ValueError(f"Unexpected or duplicate query_id: {qid}")
        seen.add(qid)
        expected = ref_by_id[qid]
        actual = item["results"]
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(
                f"Query {qid}: expected {len(expected)} hits, got {len(actual) if isinstance(actual, list) else type(actual).__name__}"
            )
        for rank, (exp_hit, act_hit) in enumerate(zip(expected, actual, strict=True), 1):
            if not isinstance(act_hit, dict) or set(act_hit) != {"doc_id", "score"}:
                raise ValueError(f"Query {qid} rank {rank}: hit must have keys doc_id and score")
            if int(act_hit["doc_id"]) != int(exp_hit["doc_id"]):
                raise ValueError(
                    f"Query {qid} rank {rank}: doc_id mismatch (expected {exp_hit['doc_id']}, got {act_hit['doc_id']})"
                )
            act_score = float(act_hit["score"])
            exp_score = float(exp_hit["score"])
            if not math.isfinite(act_score) or not math.isclose(
                act_score, exp_score, abs_tol=abs_tol, rel_tol=rel_tol
            ):
                raise ValueError(
                    f"Query {qid} rank {rank}: BM25 score mismatch (expected {exp_score:.12f}, got {act_score:.12f})"
                )
    if len(seen) != len(ref_by_id):
        raise ValueError("Missing query results")


def multifile_score(labels, predictions):
    values = [p for (p,) in matched(labels, predictions, ("prediction",), (0.0, 10.0))]
    actual = [float(row["label"]) for row in labels]
    n = len(actual)
    mse = statistics.fmean((y - p) ** 2 for y, p in zip(actual, values, strict=True))
    rmse = math.sqrt(mse)
    mae = statistics.fmean(abs(y - p) for y, p in zip(actual, values, strict=True))
    mean_y = statistics.fmean(actual)
    ss_tot = math.fsum((y - mean_y) ** 2 for y in actual)
    ss_res = math.fsum((y - p) ** 2 for y, p in zip(actual, values, strict=True))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    return {
        "metric": "rmse",
        "score": rmse,
        "mae": mae,
        "r2": r2,
        "rows": n,
    }


def sqlanalytics_check(expected_rows, actual_rows, *, abs_tol=1e-6, rel_tol=1e-6):
    if not actual_rows:
        raise ValueError("Empty SQL analytics KPI output")
    if tuple(actual_rows[0].keys()) != SQL_ALL_COLUMNS:
        raise ValueError(f"Wrong KPI columns: expected {list(SQL_ALL_COLUMNS)}, got {list(actual_rows[0].keys())}")
    if len(actual_rows) != len(expected_rows):
        raise ValueError(f"KPI row count mismatch: expected {len(expected_rows)}, got {len(actual_rows)}")
    total_gross = 0.0
    for idx, (exp, act) in enumerate(zip(expected_rows, actual_rows, strict=True)):
        exp_key = tuple(exp[col] for col in SQL_KEY_COLUMNS)
        act_key = tuple(act[col] for col in SQL_KEY_COLUMNS)
        if act_key != exp_key:
            raise ValueError(f"KPI row {idx} key/order mismatch: expected {exp_key}, got {act_key}")
        for col in SQL_INT_COLUMNS:
            try:
                act_int = int(act[col])
                exp_int = int(exp[col])
            except ValueError as exc:
                raise ValueError(f"KPI row {idx} column {col} is not an integer: {act[col]}") from exc
            if act_int != exp_int:
                raise ValueError(f"KPI row {idx} {exp_key} {col} mismatch: expected {exp_int}, got {act_int}")
        for col in SQL_FLOAT_COLUMNS:
            try:
                act_val = float(act[col])
                exp_val = float(exp[col])
            except ValueError as exc:
                raise ValueError(f"KPI row {idx} column {col} is not a float: {act[col]}") from exc
            if not math.isfinite(act_val) or not math.isclose(act_val, exp_val, abs_tol=abs_tol, rel_tol=rel_tol):
                raise ValueError(f"KPI row {idx} {exp_key} {col} mismatch: expected {exp_val:.6f}, got {act_val:.6f}")
        total_gross += float(act["gross_revenue_gbp"])
    return {
        "rows": len(actual_rows),
        "total_gross_revenue_gbp": round(total_gross, 4),
        "exact_match": True,
    }
