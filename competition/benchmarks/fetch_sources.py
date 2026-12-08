# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Download only fixed, unauthenticated public sources into source-cache."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfileobj
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "source-cache"
POLY = "https://huggingface.co/datasets/Samfisheryu/polymarket_data/resolve/563d943c83f949fb2640bdb24c63782239b1e660/full.jsonl"
ODDS = "https://raw.githubusercontent.com/tipsaudit/track-record-public/872ca7247d120c217bf5ee806b936f25a0d3360c/data/latest.json"
CRYPTO_REV = "42175e642e1e3c448a065bdcbae2127f90a75ea3"
ASSETS = ("BTC", "ETH", "SOL")
EXTRA_ASSETS = ("BNB", "ADA")
MULTI_CRYPTO_ASSETS = ASSETS + EXTRA_ASSETS
ETFS = ("SPY", "QQQ")
ETF_REV = "36adf234a7b98e1bb30356350a9274d33e63f835"
ETF_SOURCE = f"https://raw.githubusercontent.com/Sixian-Li/plain-backtest/{ETF_REV}/data/processed/daily"

UCI = {
    "bike.zip": "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
    "news.zip": "https://archive.ics.uci.edu/static/public/332/online+news+popularity.zip",
    "air.zip": "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip",
}
UCI_WAVE2 = {
    "news_aggregator.zip": "https://archive.ics.uci.edu/static/public/359/news+aggregator.zip",
    "wine_quality.zip": "https://archive.ics.uci.edu/static/public/186/wine+quality.zip",
    "online_retail.zip": "https://archive.ics.uci.edu/static/public/352/online+retail.zip",
}


def download(name, url):
    target = CACHE / name
    if target.is_file():
        return target
    temporary = target.with_suffix(target.suffix + ".part")
    try:
        request = Request(url, headers={"User-Agent": "public-research-pack/1.0"})
        with urlopen(request, timeout=45) as response, temporary.open("wb") as output:
            copyfileobj(response, output, length=1024 * 1024)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def candle(asset, year, month):
    symbol = f"{asset}USDT"
    name = f"{symbol}-1d-{year}-{month:02}.parquet"
    path = f"data/interval_id=1d/symbol_id={symbol}/year={year}/month={month:02}/{name}"
    return name, f"https://media.githubusercontent.com/media/Speirsy11/crypto-dataset/{CRYPTO_REV}/{path}"


def sources():
    CACHE.mkdir(exist_ok=True)
    downloads = list(UCI.items())
    downloads.extend((f"{asset}.csv", f"{ETF_SOURCE}/{asset}.csv") for asset in ETFS)
    downloads.extend(
        candle(asset, year, month)
        for asset in MULTI_CRYPTO_ASSETS
        for year in range(2021, 2027)
        for month in range(1, (6 if year == 2026 else 13))
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(lambda item: download(*item), downloads):
            pass


def wave2_sources():
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(lambda item: download(*item), UCI_WAVE2.items()):
            pass


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["core", "markets", "odds", "wave2"])
    args = parser.parse_args()
    if args.group == "core":
        sources()
    elif args.group == "wave2":
        wave2_sources()
    elif args.group == "markets":
        print(download("polymarket.jsonl", POLY).name)
    else:
        print(download("odds.json", ODDS).name)
