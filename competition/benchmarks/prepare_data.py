# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Build deterministic public workspaces and keep final evaluation rows separate."""

import argparse
import json
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_EVEN, Decimal
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
from fetch_sources import ASSETS, CACHE, ETFS, MULTI_CRYPTO_ASSETS, ROOT, candle

IDS = (
    "p01_tabular_forecast",
    "p02_polymarket_alpha",
    "p03_crypto_walkforward_alpha",
    "p04_montecarlo_speedup",
    "p05_low_snr_signal_hunt",
    "p06_data_pipeline_optimization",
    "p07_polymarket_taker_alpha",
    "p08_multiasset_net_alpha",
)
AIR_COLUMNS = ["id", "time", "station", "pm10", "no2", "co", "temp_c", "dewp", "wind"]
PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]


def dirs(index):
    root = ROOT / "problems" / IDS[index]
    data, hidden = root / "workspace" / "data", root / "hidden_eval"
    if (data.parent / ".git").exists():
        raise SystemExit(f"{IDS[index]} already has a baseline repository. Rebuild in an empty pack.")
    data.mkdir(parents=True, exist_ok=True)
    hidden.mkdir(parents=True, exist_ok=True)
    return data, hidden


def write_splits(index, train, val, test):
    data, hidden = dirs(index)
    for folder, name, frame in ((data, "train", train), (data, "val", val), (hidden, "test", test)):
        frame.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")
        print(IDS[index], name, len(frame))


def bike():
    with ZipFile(CACHE / "bike.zip") as z, z.open("hour.csv") as f:
        raw = pd.read_csv(f)
    frame = raw.rename(columns={"instant": "id", "cnt": "label", "hr": "hour"})
    frame["time"] = frame.pop("dteday") + "T" + frame.hour.astype(str).str.zfill(2) + ":00:00"
    frame = frame[
        [
            "id",
            "time",
            "hour",
            "season",
            "holiday",
            "weekday",
            "workingday",
            "weathersit",
            "temp",
            "atemp",
            "hum",
            "windspeed",
            "label",
        ]
    ]
    write_splits(
        0,
        frame[frame.time < "2012-04"],
        frame[(frame.time >= "2012-04") & (frame.time < "2012-09")],
        frame[frame.time >= "2012-09"],
    )


def timestamp(value):
    return datetime.fromisoformat(value).astimezone(UTC) if value else None


def market_rows(path):
    invalid = 0
    with path.open() as source:
        for line in source:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                invalid += 1
                continue
            if event["ground_truth_status"] != "resolved":
                continue
            days = {day[:10]: i for i, day in enumerate(event["daily_index"])}
            for market in event["markets"]:
                if market["yes_resolved"] not in (0, 1):
                    continue
                opened = timestamp(market["start_date"] or market["created_at"])
                closed = timestamp(market["closed_time"])
                if opened is None or closed is None:
                    continue
                session = opened.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
                available = session + timedelta(days=3)
                # Require three complete UTC sessions and one more day of trading.
                if available + timedelta(days=1) > closed:
                    continue
                if closed >= datetime(2026, 12, 7, tzinfo=UTC):
                    continue
                history = event["raw_yes_history"].get(market["label"], [])
                keys = [(session + timedelta(days=i)).date().isoformat() for i in range(3)]
                indices = [days.get(key) for key in keys]
                if any(i is None or i >= len(history) for i in indices):
                    continue
                prices = [history[i] for i in indices]
                if any(p is None or not 0 < p < 1 for p in prices):
                    continue
                yield {
                    "event": str(event["event_id"]),
                    "closed": closed.isoformat(),
                    "time": available.isoformat(),
                    "multi": int(event["num_markets"] > 1),
                    "p2": prices[0],
                    "p1": prices[1],
                    "mid": prices[2],
                    "label": market["yes_resolved"],
                }

    if invalid:
        print(f"Skipped {invalid} malformed archive lines")
    if invalid > 30:
        raise ValueError("Unexpected amount of malformed archive data")


def markets(use_odds):
    if use_odds:
        raw = json.loads((CACHE / "odds.json").read_text())["predictions"]
        matches = [
            {
                "event": str(row["id"]),
                "closed": row["kickoff_utc"],
                "time": row["logged_at_utc"],
                "multi": 0,
                "p2": None,
                "p1": None,
                "mid": row["prediction_probability"],
                "odds": row["prediction_odds_taken"],
                "label": int(row["prediction_won"]),
            }
            for row in raw
            if row["settled"] == 1
            and row["logged_before_kickoff"] == 1
            and row["prediction_won"] in (0, 1)
            and row["prediction_odds_taken"]
            and row["logged_at_utc"] < row["kickoff_utc"]
            and 0 < row["prediction_probability"] < 1
        ]
        frame = pd.DataFrame(matches)
        # The fallback supplies actual decimal odds for the selected outcome only.
        frame["ask_yes"] = 1 / frame.pop("odds")
        frame["ask_no"] = 1.0
        boundaries = ("2026-09-01", "2026-10-15")
    else:
        frame = pd.DataFrame(market_rows(CACHE / "polymarket.jsonl"))
        frame["ask_yes"] = (frame.mid + 0.01).clip(upper=1.0)
        frame["ask_no"] = (1 - frame.mid + 0.01).clip(upper=1.0)
        boundaries = ("2026-04-01", "2026-05-01")

    frame = frame.sort_values(["time", "event"], kind="stable").reset_index(drop=True)
    frame.insert(0, "id", range(1, len(frame) + 1))
    by_event = frame.groupby("event").agg(opened=("time", "min"), resolved=("closed", "max"))
    val_start, test_start = boundaries
    val_closed = (datetime.fromisoformat(val_start) - timedelta(days=3)).date().isoformat()
    test_closed = (datetime.fromisoformat(test_start) - timedelta(days=3)).date().isoformat()
    masks = [
        by_event.resolved < val_closed,
        (by_event.opened >= val_start) & (by_event.resolved < test_closed),
        by_event.opened >= test_start,
    ]
    sets = [frame[frame.event.isin(by_event.index[mask])].drop(columns=["event", "closed"]) for mask in masks]
    if len(frame) < 1000 or any(len(part) < 100 for part in sets):
        raise ValueError(f"Too few resolved contracts for a chronological split: {[len(part) for part in sets]}")
    write_splits(1, *sets)
    data, _ = dirs(1)
    (data / "source.json").write_text(
        json.dumps(
            {"kind": "football-odds" if use_odds else "polymarket", "val_start": val_start, "test_start": test_start}
        )
        + "\n"
    )


def crypto():
    series = []
    for asset in ASSETS:
        parts = [
            pd.read_parquet(CACHE / candle(asset, year, month)[0])
            for year in range(2021, 2027)
            for month in range(1, (6 if year == 2026 else 13))
        ]
        rows = pd.concat(parts).set_index("timestamp").sort_index()
        if not rows.index.is_unique or (rows["source_rows"] < 1).any():
            raise ValueError(f"Invalid daily candles for {asset}")
        rows.index = rows.index.strftime("%Y-%m-%d")
        expected = pd.date_range("2021-01-01", "2026-05-31").strftime("%Y-%m-%d")
        if list(rows.index) != list(expected):
            raise ValueError(f"Incomplete crypto calendar for {asset}")
        series.append(rows[PRICE_COLUMNS].add_prefix(f"{asset}_"))
    for asset in ETFS:
        rows = pd.read_csv(CACHE / f"{asset}.csv").set_index("date").sort_index()
        rows = rows.loc["2021-01-01":"2026-05-31"]
        if not rows.index.is_unique or len(rows) < 1300:
            raise ValueError(f"Incomplete ETF calendar for {asset}")
        series.append(rows[PRICE_COLUMNS].add_prefix(f"{asset}_"))
    if not series[-2].index.equals(series[-1].index):
        raise ValueError("The two ETF calendars do not agree")
    frame = pd.concat(series, axis=1, join="inner").sort_index()
    if len(frame) != len(series[-1]) or frame.isna().any().any():
        raise ValueError("Incomplete five-asset calendar")
    frame.insert(0, "time", frame.index)
    frame.insert(0, "id", range(1, len(frame) + 1))
    write_splits(
        2,
        frame[frame.time < "2025"],
        frame[(frame.time >= "2025") & (frame.time < "2026")],
        frame[frame.time >= "2026"],
    )


def montecarlo():
    data, hidden = dirs(3)
    template = {"spot": 100.0, "strike": 100.0, "barrier": 70.0, "rate": 0.03, "vol": 0.26, "years": 1.0}
    smoke = {**template, "seed": 4039, "paths": 2048, "steps": 32, "checks": [0, 9, 821, 2047]}
    bench = {**template, "seed": 19321, "paths": 65536, "steps": 48, "checks": [0, 102, 8221, 65535]}
    hidden_bench = {
        **bench,
        "seed": 813207,
        "checks": [22, 817, 7011, 9023, 15004, 64718],
        "strike": 98.0,
        "spot": 101.0,
        "barrier": 64.0,
        "vol": 0.31,
        "years": 1.2,
    }
    cases = [
        hidden_bench,
        {**smoke, "seed": 771903, "strike": 118.0, "barrier": 91.0},
        {**smoke, "seed": 12449, "vol": 0.0, "paths": 1024, "checks": [0, 44, 811]},
        {**smoke, "seed": 3071, "barrier": 100.0, "paths": 32, "checks": [0, 27]},
        {**smoke, "seed": 43276, "rate": -0.03, "paths": 63, "steps": 1, "checks": [0, 62]},
        {**smoke, "seed": 52019, "paths": 1, "steps": 17, "checks": [0]},
    ]
    for path, case in [
        (data / "smoke.json", [smoke]),
        (data / "benchmark.json", [bench]),
        (hidden / "cases.json", cases),
    ]:
        path.write_text(json.dumps(case, indent=2) + "\n")


def news():
    with ZipFile(CACHE / "news.zip") as z:
        name = next(n for n in z.namelist() if n.endswith("/OnlineNewsPopularity.csv"))
        frame = pd.read_csv(z.open(name), skipinitialspace=True)
    columns = [
        "n_tokens_title",
        "n_tokens_content",
        "n_unique_tokens",
        "num_hrefs",
        "num_self_hrefs",
        "num_imgs",
        "num_videos",
        "average_token_length",
        "num_keywords",
        "is_weekend",
        "global_subjectivity",
        "global_sentiment_polarity",
        "title_subjectivity",
        "title_sentiment_polarity",
        "rate_positive_words",
        "rate_negative_words",
    ]
    topics = [f"LDA_{i:02}" for i in range(5)]
    channel = [name for name in frame if name.startswith("data_channel_is_")]
    rows = frame[columns + channel].copy()
    rows["time"] = (pd.Timestamp("2015-01-08") - pd.to_timedelta(frame.timedelta, unit="D")).dt.date.astype(str)
    for name in topics:
        rows[name.lower()] = frame[name].map(lambda value: f"{value:.8f}".replace(".", ","))
    rows.insert(0, "id", range(1, len(rows) + 1))
    rows["label"] = (frame.shares >= 2200).astype(int)
    rows = rows.sort_values(["time", "id"])
    # Leave 30-day gaps for outcomes to mature. The source does not track per-share timestamps.
    write_splits(
        4,
        rows[rows.time < "2014-02-01"],
        rows[(rows.time >= "2014-03-03") & (rows.time < "2014-07-01")],
        rows[(rows.time >= "2014-07-31") & (rows.time <= "2014-12-08")],
    )


def air():
    fields = ["PM10", "NO2", "CO", "TEMP", "DEWP", "WSPM"]
    with ZipFile(CACHE / "air.zip") as outer:
        nested = next(name for name in outer.namelist() if name.endswith(".zip"))
        with ZipFile(BytesIO(outer.read(nested))) as inner:
            files = [
                name for name in inner.namelist() if any(s in name for s in ("Aotizhongxin", "Changping", "Gucheng"))
            ]
            frame = pd.concat([pd.read_csv(inner.open(name)) for name in files], ignore_index=True)
    frame["local"] = pd.to_datetime(frame[["year", "month", "day", "hour"]])
    frame = frame.sort_values(["local", "station"]).reset_index(drop=True)
    frame = frame[frame["PM2.5"].notna()].reset_index(drop=True)
    frame.insert(0, "id", np.arange(1, len(frame) + 1))
    frame["label"] = (frame["PM2.5"] >= 115).astype(int)
    data, hidden = dirs(5)
    for location, name, part in (
        (data, "train", frame[frame.local < "2015-03-01"]),
        (data, "val", frame[(frame.local >= "2015-03-01") & (frame.local < "2016-03-01")]),
        (hidden, "test", frame[frame.local >= "2016-03-01"]),
    ):
        clean = part[["id", "local", "station", *fields]].copy()
        clean.columns = AIR_COLUMNS
        clean["time"] = (part.local - np.timedelta64(8, "h")).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        clean["station"] = clean.station.str.lower()
        raw = clean.copy()
        raw["temp_c"] = raw["temp_c"].astype(object)
        funky = part.id % 11 == 0
        raw.loc[funky, "time"] = part.loc[funky, "local"].dt.strftime("%Y/%m/%d %H:%M")
        raw.loc[funky, "station"] = " " + part.loc[funky, "station"].str.upper() + " "
        raw.loc[funky, "temp_c"] = clean.loc[funky, "temp_c"].map(
            lambda value: f"{value * 1.8 + 32:.2f}F" if pd.notna(value) else " NA "
        )
        raw["rev"] = 1
        stale = raw[raw.id % 79 == 0].copy()
        stale["rev"] = 0
        stale["pm10"] = stale["pm10"].fillna(0) + 99
        malformed = raw[raw.id % 233 == 0].copy()
        malformed["id"] += 500000
        malformed["time"] = "invalid"
        raw = pd.concat([raw, stale, malformed]).sample(frac=1.0, random_state=722)
        raw.to_csv(location / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6g")
        part[["id", "label"]].to_csv(location / f"{name}_labels.csv", index=False, lineterminator="\n")
        if name == "test":
            # The Fahrenheit export loses precision. Derive the expected canonical value from the encoded reading.
            exported = (part.loc[funky, "TEMP"] * 1.8 + 32).map(lambda value: f"{value:.2f}")
            clean.loc[funky, "temp_c"] = exported.map(
                lambda value: (
                    float(((Decimal(value) - 32) * 5 / 9).quantize(Decimal("0.1"), rounding=ROUND_HALF_EVEN))
                    if value != "nan"
                    else np.nan
                )
            )
            clean["temp_c"] = clean["temp_c"].mask(clean["temp_c"].eq(0), 0.0)
            clean.to_csv(hidden / "test_clean.csv", index=False, lineterminator="\n", float_format="%.6g")
        print(IDS[5], name, len(clean), "clean rows,", len(raw), "raw rows")


def taker_market_rows(path):
    invalid = 0
    domain_rules = (
        ("sports", {"sports", "soccer", "cricket", "nba", "nfl", "nhl", "mlb", "tennis", "games"}),
        ("weather", {"weather", "daily-temperature", "highest-temperature"}),
        ("politics", {"politics", "elections", "trump", "us-politics"}),
        ("crypto", {"crypto", "bitcoin", "ethereum", "solana"}),
    )
    with path.open() as source:
        for line in source:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                invalid += 1
                continue
            if event["ground_truth_status"] != "resolved":
                continue
            days = {day[:10]: i for i, day in enumerate(event["daily_index"])}
            event_vols = {item["date"][:10]: item for item in (event.get("daily_volume") or [])}
            market_vols = event.get("daily_volume_by_market") or {}
            psum_list = event.get("daily_probability_sum") or []
            tag_strs = {
                t.lower() if isinstance(t, str) else str(t.get("label", "")).lower() for t in (event.get("tags") or [])
            }
            domain = "other"
            for name, keys in domain_rules:
                if tag_strs & keys:
                    domain = name
                    break
            for market in event["markets"]:
                if market["yes_resolved"] not in (0, 1):
                    continue
                opened = timestamp(market["start_date"] or market["created_at"])
                closed = timestamp(market["closed_time"])
                if opened is None or closed is None:
                    continue
                session = opened.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
                available = session + timedelta(days=3)
                # Require 3 observation sessions, 1 execution session, and at least 1 more day before resolution.
                if available + timedelta(days=2) > closed:
                    continue
                if closed >= datetime(2026, 12, 7, tzinfo=UTC):
                    continue
                history = event["raw_yes_history"].get(market["label"], [])
                keys = [(session + timedelta(days=i)).date().isoformat() for i in range(4)]
                indices = [days.get(key) for key in keys]
                if any(i is None or i >= len(history) for i in indices):
                    continue
                prices = [history[i] for i in indices]
                if any(p is None or not 0 < p < 1 for p in prices):
                    continue
                mvol_map = {item["date"][:10]: item for item in (market_vols.get(str(market["market_id"])) or [])}
                vols = [float(mvol_map.get(key, {}).get("notional", 0.0)) for key in keys[:3]]
                trades = [int(mvol_map.get(key, {}).get("trades", 0)) for key in keys[:3]]
                if sum(vols) < 25.0 or trades[2] < 1:
                    continue
                psum0 = (
                    psum_list[indices[2]] if indices[2] < len(psum_list) and psum_list[indices[2]] is not None else 1.0
                )
                if psum0 > 1.5:
                    continue
                ev0 = event_vols.get(keys[2], {})
                liq = float(np.log1p(vols[2]) + 0.5 * np.log1p(trades[2]))
                half_spread = float(np.clip(0.025 - 0.0020 * liq, 0.006, 0.025))
                yield {
                    "event": str(event["event_id"]),
                    "closed": closed.isoformat(),
                    "time": available.isoformat(),
                    "num_markets": int(event["num_markets"]),
                    "neg_risk": int(bool(event.get("neg_risk"))),
                    "domain": domain,
                    "p2": round(float(prices[0]), 6),
                    "p1": round(float(prices[1]), 6),
                    "mid": round(float(prices[2]), 6),
                    "vol2": round(vols[0], 2),
                    "vol1": round(vols[1], 2),
                    "vol0": round(vols[2], 2),
                    "trades2": trades[0],
                    "trades1": trades[1],
                    "trades0": trades[2],
                    "event_vol0": round(float(ev0.get("notional", 0.0)), 2),
                    "event_trades0": int(ev0.get("trades", 0)),
                    "prob_sum": round(float(psum0), 6),
                    "half_spread": round(half_spread, 6),
                    "exec_mid": round(float(prices[3]), 6),
                    "label": int(market["yes_resolved"]),
                }
    if invalid:
        print(f"Skipped {invalid} malformed archive lines")
    if invalid > 30:
        raise ValueError("Unexpected amount of malformed archive data")


def polymarket_taker():
    frame = pd.DataFrame(taker_market_rows(CACHE / "polymarket.jsonl"))
    frame = frame.sort_values(["time", "event", "mid", "vol0"], kind="stable").reset_index(drop=True)
    frame.insert(0, "id", range(1, len(frame) + 1))
    by_event = frame.groupby("event").agg(opened=("time", "min"), resolved=("closed", "max"))
    val_start, test_start = "2026-03-22", "2026-04-10"
    val_closed = (datetime.fromisoformat(val_start) - timedelta(days=3)).date().isoformat()
    test_closed = (datetime.fromisoformat(test_start) - timedelta(days=3)).date().isoformat()
    masks = [
        by_event.resolved < val_closed,
        (by_event.opened >= val_start) & (by_event.resolved < test_closed),
        by_event.opened >= test_start,
    ]
    sets = [frame[frame.event.isin(by_event.index[mask])].drop(columns=["event", "closed"]) for mask in masks]
    if any(len(part) < 500 for part in sets):
        raise ValueError(f"Too few active contracts for chronological taker split: {[len(part) for part in sets]}")
    write_splits(6, *sets)
    data, _ = dirs(6)
    (data / "source.json").write_text(
        json.dumps({"kind": "polymarket-taker", "val_start": val_start, "test_start": test_start, "gap_days": 3})
        + "\n"
    )


def multiasset():
    series = []
    for asset in MULTI_CRYPTO_ASSETS:
        parts = [
            pd.read_parquet(CACHE / candle(asset, year, month)[0])
            for year in range(2021, 2027)
            for month in range(1, (6 if year == 2026 else 13))
        ]
        rows = pd.concat(parts).set_index("timestamp").sort_index()
        if not rows.index.is_unique or (rows["source_rows"] < 1).any():
            raise ValueError(f"Invalid daily candles for {asset}")
        rows.index = rows.index.strftime("%Y-%m-%d")
        expected = pd.date_range("2021-01-01", "2026-05-31").strftime("%Y-%m-%d")
        if list(rows.index) != list(expected):
            raise ValueError(f"Incomplete crypto calendar for {asset}")
        series.append(rows[PRICE_COLUMNS].add_prefix(f"{asset}_"))
    for asset in ETFS:
        rows = pd.read_csv(CACHE / f"{asset}.csv").set_index("date").sort_index()
        rows = rows.loc["2021-01-01":"2026-05-31"]
        if not rows.index.is_unique or len(rows) < 1300:
            raise ValueError(f"Incomplete ETF calendar for {asset}")
        series.append(rows[PRICE_COLUMNS].add_prefix(f"{asset}_"))
    if not series[-2].index.equals(series[-1].index):
        raise ValueError("The two ETF calendars do not agree")
    frame = pd.concat(series, axis=1, join="inner").sort_index()
    if len(frame) != len(series[-1]) or frame.isna().any().any():
        raise ValueError("Incomplete seven-asset calendar")
    frame.insert(0, "time", frame.index)
    frame.insert(0, "id", range(1, len(frame) + 1))
    write_splits(
        7,
        frame[frame.time < "2025"],
        frame[(frame.time >= "2025") & (frame.time < "2026")],
        frame[frame.time >= "2026"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--football-odds", action="store_true", help="Use the licensed football fallback in problem 02."
    )
    parser.add_argument("--only", type=int, choices=range(1, 9))
    args = parser.parse_args()
    builders = (bike, lambda: markets(args.football_odds), crypto, montecarlo, news, air, polymarket_taker, multiasset)
    for index, builder in enumerate(builders, 1):
        if args.only in (None, index):
            builder()
