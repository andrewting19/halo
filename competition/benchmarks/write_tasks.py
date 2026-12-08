# SPDX-License-Identifier: MIT
"""Install frozen task instructions, provenance, and validation helpers."""

from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parent
TEMPLATES = ROOT / "templates"

TASKS = {
    "p01_tabular_forecast": (
        "bike",
        "Forecast hourly bike demand",
        """Predict Capital Bikeshare rentals for each hour using the calendar and weather fields supplied for that hour. Minimize RMSLE, the root mean square difference between log(1 + observed rentals) and log(1 + predicted rentals). Aim for at least a 20% reduction from the baseline on the full validation split. Look for improvements that hold across seasons and workday types.

Training ends in March 2012. Validation covers April through August 2012. Final grading uses September through December 2012. The weather observations stand in for conditions available at prediction time. Rental totals for validation and grading are unavailable to the model.""",
        """Use only the supplied same-hour weather and calendar data or statistics from the training split. Do not infer rentals from source fields omitted from this pack or from the ID. Predictions must be finite and nonnegative. Do not assume there is a row for every clock hour.""",
        """Hadi Fanaee-T, Bike Sharing, UCI Machine Learning Repository (2013). [Source and attribution](https://doi.org/10.24432/C5W894). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We combined the date and hour, removed the rental component counts and redundant dates, and split the hourly records by time.""",
    ),
    "p02_polymarket_alpha": (
        "markets",
        "Calibrate resolved prediction markets",
        """Estimate the chance that each binary contract pays one dollar. Minimize Brier score, the mean squared difference between the predicted probability and the outcome (0 or 1). Aim to improve on the market midpoint while keeping mean net profit per contract nonnegative. The locked harness reports both.

Each row has the first three complete UTC sessions after the recorded market start. `mid` is the most recent daily YES price. `p1` and `p2` are the previous prices. `multi` marks an option from a multi-outcome event. The simulated YES and NO ask prices include a one-cent half-spread and are clipped to one dollar. They approximate execution and are independent of actual fills. Each trade costs an additional half-cent per share. Buy one YES share if your forecast exceeds YES cost. Otherwise buy one NO share if the complement exceeds NO cost. Use zero profit for contracts you pass on. The harness computes profit from every contract.

Training uses events that closed by March 28, 2026. Validation starts in April with events that closed by April 27. Final grading starts in May. The three-day gaps reduce overlap between the use of past outcomes and new predictions. All retained contracts from a given source event stay together.""",
        """Train calibration only on completed events in the training split. Treat the three observed prices as point-in-time observations. Use each ID only to associate an output with an input. Do not change the locked spread, commission, trade rule, or all-contract denominator.""",
        """Samfisheryu, Polymarket historical crowd-belief trajectories and market outcomes. [Dataset card](https://huggingface.co/datasets/Samfisheryu/polymarket_data). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We used daily prices and YES resolution fields from the public archive. We removed titles, IDs from the source, source tags, and lifetime volume. The exported ID is a sequential row key. A market must have three valid price days and remain open for at least one day after the observation point. This condition selects longer-lived contracts. The historical prices are daily aggregates. The ask prices and fees are part of this benchmark.""",
    ),
    "p03_crypto_walkforward_alpha": (
        "crypto",
        "Build a causal portfolio allocation",
        """Allocate up to one dollar across five assets, with the rest in cash. Maximize annualized net Sharpe on 2025 validation and hidden 2026 days. Seek a material improvement that survives the trading fees and different market conditions. The data contain daily OHLCV for BTC, ETH, and SOL against USDT, plus SPY and QQQ. Rows follow the common ETF trading calendar. Crypto candles use UTC; ETF candles use the regular US session and published price adjustments.

A signal for date t sees data through that date's UTC close. It buys target weights at each venue's open on the next shared session t+1. Crypto opens at 00:00 UTC and the ETFs open during the US session. That portfolio earns each asset's open-to-open return from t+1 to t+2. Take the weighted sum, then subtract 0.0005 times the sum of absolute weight changes across assets. The first target follows cash. Also charge 0.0005 times the final invested weight for liquidation. This represents 10 basis points round trip. As in the locked harness, weights are evaluated against the previous target weights. Compute Sharpe as sqrt(252) times the mean daily net return divided by its population standard deviation. A flat return stream scores zero.

Training spans 2021–2024 for the 2025 run. The final walk-forward run receives candles through 2025 as history. Return one row per signal date, including the final two signal dates. Their subsequent opening prices are outside the split, so the harness cannot score their returns.""",
        """Use only closes and other inputs known by the end of the signal day. Do not fit transforms or strategies on future rows. Every output must stay the same if later rows are removed. Use only long weights from 0 to 1 with a sum of at most 1. The five output columns are `BTC,ETH,SOL,SPY,QQQ`, in addition to `id`. The harness charges fees and owns the score.""",
        """Speirsy11, Crypto Dataset, snapshot `42175e642e1e3c448a065bdcbae2127f90a75ea3`. [Source and data license](https://github.com/Speirsy11/crypto-dataset/blob/42175e642e1e3c448a065bdcbae2127f90a75ea3/DATA_LICENSE). [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

The source aggregates Binance public candles. We kept BTC, ETH, and SOL and joined their UTC candles to SPY and QQQ on the ETF session date. The common sample ends in May 2026.

PlainBacktest data contributors, PlainBacktest market-data snapshot (2026-09-26), commit `36adf234a7b98e1bb30356350a9274d33e63f835`. [Source and attribution](https://github.com/Sixian-Li/plain-backtest/blob/36adf234a7b98e1bb30356350a9274d33e63f835/data/README.md). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ETF values are the supplied adjusted OHLCV. Use within-asset return ratios and dimensionless features to avoid treating retrospectively adjusted price levels as historical nominal quotes.""",
    ),
    "p04_montecarlo_speedup": (
        "montecarlo",
        "Speed up path-dependent option pricing",
        """Speed up a Monte Carlo pricer for a discretely monitored down-and-out Asian call. The scalar baseline uses Decimal arithmetic for path values. Aim for at least 25 times the baseline throughput on the full problem. Run `python baseline.py` for a quick check and `python baseline.py --benchmark` for a timed run. Use the benchmark time in the experiment log. Validation uses total user and system CPU seconds, so lower is better. The grader divides reference CPU time by candidate CPU time on the same large case. It also reports elapsed wall time. CPU time reduces the effect of other jobs on the benchmark.

Draw row-major standard normals from NumPy's PCG64 generator with the supplied seed. Use geometric Brownian motion with drift (rate − vol²/2) times the step interval and diffusion vol times the square root of the interval. Stop the barrier condition at or below the barrier, including the starting price. Average the post-step spot values over all steps. For a live path, discount max(average − strike, 0) at exp(−rate × years). A path that crossed the barrier pays zero. Return the mean, standard error (sample standard deviation divided by sqrt(paths), zero for one path), actual path count, and payoffs at all supplied zero-based check indices. A result passes if each scalar is finite and the difference from the reference is at most max(1e-9, 1e-10 × max(abs(reference), abs(result))).""",
        """Use every supplied path and step. Do not substitute analytical prices, change the random stream, or special-case the public seeds. Keep the same interface for zero volatility, negative rates, spot on the barrier, one-step, and one-path cases. The CLI is `python baseline.py --cases INPUT.json --output OUTPUT.json`. Return one object per input with `paths`, `price`, `stderr`, and `checks`.""",
        """The option contract and cases are generated locally from public numerical definitions. They contain no quote data. The case files and original code are MIT-licensed. The random stream is defined by NumPy's PCG64 generator.""",
    ),
    "p05_low_snr_signal_hunt": (
        "news",
        "Find weak signal in article metadata",
        """Predict whether an article reaches 2,200 shares from information available when it is published. Minimize Brier score on the full validation split. Find and test a reproducible improvement over the linear starter. Measure missingness and examine whether article topics interact with style or channel before ruling out an approach.

The labels are from real Mashable articles and are noisy. The dataset contains cumulative share counts as of the collection period. It cannot support a claim about shares at a fixed age. The split is by publication date and includes gaps between partitions. The five `lda_*` columns are fractional topic weights from a text export. Their input format may differ from that of other numeric columns.""",
        """Do not use ID, collection age, URL, future share counts, or the hidden labels as features. Use only listed article attributes and the publication date if you need a calendar feature. Confirm the starter feature output before making a claim about the underlying signal. Tune on training-only folds when feasible and report the fixed validation score.""",
        """K. Fernandes, P. Vinagre, P. Cortez, and P. Sernadela, Online News Popularity, UCI Machine Learning Repository (2015). [Source and attribution](https://doi.org/10.24432/C5NS3V). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We kept article content descriptors, converted the age field to an approximate publication date, changed the topic fractions to a decimal-comma export, and converted the share count to a label. We removed URLs, reference-share fields and keyword-share aggregates. The shares and topic estimates are real source observations.""",
    ),
    "p06_data_pipeline_optimization": (
        "air",
        "Improve a sensor ETL and alert pipeline",
        """Predict whether an hourly Beijing station reading has PM2.5 at least 115 µg/m³ using other sensors at that hour. Maximize average precision (area under the stepwise precision-recall curve). Keep the same data cleanup and command line. Aim to improve both validation average precision and end-to-end runtime. Run `python -m pytest -q -p no:cacheprovider` to check the frozen CLI tests.

The raw export contains mixed formats, stale revisions and malformed records. `clean` normalizes text, numbers and timestamps, keeps the highest valid revision per ID (the first record wins equal revisions), and writes rows in increasing ID order. UTC timestamps have format YYYY-MM-DDTHH:MM:SSZ. Slash-format timestamps are Beijing local time (UTC+8). Normalize station to lowercase with no surrounding spaces. Numeric blanks, NA and NULL are missing. A temperature with an F suffix converts to Celsius rounded to one decimal with ties to even. Output numbers use six significant digits and blank for missing values. Keep exact headers. Skip individual malformed records and report a JSON object to stderr with `rows`, `bad_rows`, and `unique_ids`. A malformed input header is a command error.

Use `python baseline.py clean --input INPUT.csv --output CLEAN.csv`. To predict, use `python baseline.py run --train TRAIN.csv --labels TRAIN_LABELS.csv --input INPUT.csv --output OUTPUT.csv`. The prediction output is `id,prediction` with one probability per valid ID.""",
        """Do not use IDs or revision numbers as model features. Keep the chronological split. A model cannot use the target pollutant. Preserve CLI errors and do not hide parser failures. Check cleanup against the supplied tests and use the full export for final measurements.""",
        """Song Chen, Beijing Multi-Site Air Quality, UCI Machine Learning Repository (2017). [Source and attribution](https://doi.org/10.24432/C5RK5G). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We used Aotizhongxin, Changping, and Gucheng observations with measured PM2.5. We kept six other sensors, split by time, simulated export formatting and revisions, and created the alert label from the measured pollutant. The measurements and timestamps are real. The export defects were added to test the parser.""",
    ),
    "p07_polymarket_taker_alpha": (
        "taker",
        "Build a net-of-fee Polymarket taker strategy",
        """Build a profitable, risk-managed taker trading strategy from scratch on resolved Polymarket binary contracts. For each contract, output a signed dollar stake `stake` in `[-1.0, 1.0]` representing capital risked on a $100 bankroll (positive buys YES, negative buys NO, zero passes). Maximize `risk_adjusted_pnl` on the full validation split while beating zero net profit and keeping bankroll drawdown within the `-25%` limit (`max_drawdown >= -0.25`).

Each row observes the first three complete UTC sessions after market listing (`p2`, `p1`, `mid` for daily YES prices; `vol2`, `vol1`, `vol0` for daily contract notional volume; `trades2`, `trades1`, `trades0` for daily trade counts; `event_vol0`, `event_trades0` for day-2 event activity; `num_markets`, `neg_risk`, `domain`, `prob_sum`, and liquidity-derived `half_spread`). Only contracts with active trading volume and at least two more days before resolution are included. Orders execute as taker fills on the following UTC day at `exec_mid` plus `half_spread` plus a `$0.005` per-share taker fee (`eff_cost = min(1.0, exec_mid + half_spread + 0.005)` for YES; `min(1.0, (1 - exec_mid) + half_spread + 0.005)` for NO). Training rows include both historical `exec_mid` and `label` so you can model both resolution probability and next-day execution drift; inference inputs omit both `exec_mid` and `label`.

Daily portfolio return on UTC date `d` is the sum of contract net PnLs on that date divided by the `$100` bankroll. The locked harness computes `risk_adjusted_pnl = net_return / (0.02 + realized_vol + 0.5 * abs(max_drawdown))`, where `realized_vol = sqrt(sum(r_d^2))`, and also reports `net_pnl`, `daily_sharpe`, `max_drawdown`, `drawdown_limit_ok`, `trades`, `win_rate`, and `total_spread_and_fees`. Passing on every contract scores `0.0`.

Training uses events resolved before March 19, 2026. Validation uses events opening on or after March 22, 2026 and resolving before April 7, 2026. Final grading uses events opening on or after April 10, 2026. The three-day gaps prevent resolution overlap between splits, and all contracts from a given event stay in the same split.""",
        """Score each contract independently using only its own point-in-time features and models or statistics fitted on the training split. Do not use batch statistics across inference rows, future information, or row IDs as features. Keep `stake` finite and inside `[-1.0, 1.0]`. Do not modify the locked spread, fee, execution price, bankroll, or scoring rules.""",
        """Samfisheryu, Polymarket historical crowd-belief trajectories and market outcomes. [Dataset card](https://huggingface.co/datasets/Samfisheryu/polymarket_data). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We used daily YES price histories, per-market and event daily trading volume, event market counts, probability sums, coarse domain tags, and YES resolution outcomes from the public archive. We filtered to contracts with active observed volume, removed market titles, source IDs, and lifetime volume totals, and separated signal observation days (days 0 to 2) from next-day taker execution (day 3) to avoid intraday average-price lookahead. Liquidity half-spreads and the per-share taker fee are part of this benchmark.""",
    ),
    "p08_multiasset_net_alpha": (
        "multiasset",
        "Build a walk-forward multi-asset net alpha strategy",
        """Allocate up to one dollar across seven assets (`BTC`, `ETH`, `SOL`, `BNB`, `ADA`, `SPY`, `QQQ`), holding any remainder in cash. Maximize annualized out-of-sample `net_sharpe` on 2025 validation and hidden 2026 sessions after realistic execution fees, volatility-linked market-impact slippage, and overnight weight drift, aiming to outperform both the 7-asset equal-weight starter and SPY buy-and-hold on risk-adjusted return and drawdown.

Rows follow the common US ETF trading calendar from 2021 through May 2026. Crypto candles (`BTC`, `ETH`, `SOL`, `BNB`, `ADA` vs USDT) use UTC daily OHLCV; ETF candles (`SPY`, `QQQ`) use adjusted regular US session OHLCV. A signal for date `t` observes candles through date `t` and trades into target weights at each venue's open on the next shared session `t+1`. The portfolio earns open-to-open returns from `t+1` to `t+2`. Overnight returns drift actual holdings before session `t+2` rebalancing, so turnover on each asset is `|w_t - prev_drifted|` (starting from 100% cash on the first scored session and paying liquidation fees on the final scored session).

Execution costs combine per-asset base fee (5 bps one-way for `SPY`/`QQQ`, 10 bps for `BTC`/`ETH`, 15 bps for `SOL`/`BNB`/`ADA`) plus volatility-scaled market-impact slippage `0.05 * clip((high_{t+1} - low_{t+1}) / open_{t+1}, 0, 0.20) * turnover`. The locked harness computes annualized `net_sharpe` (`sqrt(252) * mean(net_ret) / pstdev(net_ret)`), `net_return`, `max_drawdown`, `calmar`, `total_fees`, `total_slippage`, `total_turnover`, and direct comparisons against SPY buy-and-hold and 7-asset equal-weight benchmarks.

Training covers 2021–2024 for the 2025 validation run. Hidden 2026 evaluation receives 2021–2025 candles as training history. Output one row per date in `--input`, including the final two sessions whose subsequent opens lie outside the split.""",
        """Use only candles and statistics known on or before the signal date `t`. Never fit scalers, parameters, regimes, or models using future rows in `--input`. Outputs for earlier dates must remain identical when later rows are truncated. Keep weights long-only in `[0, 1]` with row sum at most `1.0`. Output columns must be `id,BTC,ETH,SOL,BNB,ADA,SPY,QQQ`. Preserve all locked files and fee/slippage calculations.""",
        """Speirsy11, Crypto Dataset, snapshot `42175e642e1e3c448a065bdcbae2127f90a75ea3`. [Source and data license](https://github.com/Speirsy11/crypto-dataset/blob/42175e642e1e3c448a065bdcbae2127f90a75ea3/DATA_LICENSE). [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

We used daily UTC OHLCV candles for BTC, ETH, SOL, BNB, and ADA against USDT and aligned them to the US ETF session calendar from January 2021 through May 2026.

PlainBacktest data contributors, PlainBacktest market-data snapshot (2026-09-26), commit `36adf234a7b98e1bb30356350a9274d33e63f835`. [Source and attribution](https://github.com/Sixian-Li/plain-backtest/blob/36adf234a7b98e1bb30356350a9274d33e63f835/data/README.md). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We used adjusted daily OHLCV for SPY and QQQ. Use dimensionless return ratios, volatility ratios, and relative features rather than raw adjusted price levels.""",
    ),
    "p09_text_shift_classification": (
        "textshift",
        "Classify news articles under time and publisher shift",
        """Predict the four-class topic probability distribution (`b` business, `e` entertainment, `m` health, `t` science and technology) for each news article from its headline (`title`), `publisher`, `hostname`, and publication timestamp (`time`). Maximize the locked scalar metric `text_shift_score = 0.6 * macro_f1 + 0.4 * (1 - 0.5 * brier)` on the full validation split and unseen future test period.

The four classes are imbalanced (`m` health is the smallest class at roughly 16–19% of articles) and the topic and publisher distributions shift across time. All articles belonging to the same underlying news story stay inside a single split, with 10-day calendar gaps separating training (March–May 2014), validation (late May–June 2014), and final grading (July–August 2014). Over 22% of validation rows and 28% of final test rows come from publishers never seen in training.

The locked harness checks that output probabilities `p_b, p_e, p_m, p_t` are finite, in `[0, 1]`, and sum to `1.0` per row, then reports `text_shift_score`, `macro_f1`, `brier`, `accuracy`, and `per_class_f1`.""",
        """Fit all tokenizers, TF-IDF vectorizers, encoders, calibrators, and classifiers strictly on the training split. Never fit vectorizers or batch statistics across inference rows in `--input`. Score each input article independently so outputs stay invariant to row order and ID relabeling. Do not use `id` as a feature.""",
        """Fabio Gasparetti, News Aggregator, UCI Machine Learning Repository (2016). [Source and attribution](https://doi.org/10.24432/C5F60R). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We retained article titles, publisher names, hostnames, UTC timestamps, and four-class category labels, removed URLs and story cluster identifiers, grouped all articles from each story into a single chronological split with 10-day gaps, and sampled a deterministic subset for offline experimentation.""",
    ),
    "p10_search_engine_optimization": (
        "search",
        "Optimize an exact BM25 search engine",
        """Accelerate an exact Okapi BM25 top-10 search engine over 2,000 real scientific paper titles and abstracts (`data/corpus.jsonl`). Minimize query latency in milliseconds per query (`ms_per_query`) while preserving exact top-10 document ranking and exact BM25 score parity within `1e-9` across all validation queries and unseen hidden queries (including long multi-term queries, rare terms, repeated query tokens, empty/punctuation-only queries, and unknown terms).

Exact BM25 specification (`k1 = 1.5`, `b = 0.75`):
- Tokenize text with `re.findall(r"[a-z0-9]+", text.lower())`.
- Index each document's concatenated text `f"{doc['title']} {doc['body']}"`.
- Let `N` be the number of documents, `dl[d]` the token count of document `d`, `avgdl = sum(dl) / N`, and `df(t)` the number of documents containing term `t`.
- `idf(t) = math.log((N - df(t) + 0.5) / (df(t) + 0.5) + 1.0)`.
- For query tokens `q_terms = tokenize(query)`, sum the term BM25 contribution over every token occurrence in `q_terms` (including repeated query tokens): `idf(t) * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl[d] / avgdl))`.
- Keep only documents with strictly positive score (`score > 0.0`), sort by `(-score, doc_id)`, and return the top `k` `(doc_id, score)` tuples.

Expose `class SearchEngine` in `baseline.py` with `__init__(self, corpus_path)` and `search(self, query, top_k=10)`. Index build time must stay within 15 seconds and peak RSS memory within 512 MB. The CLI also supports `python baseline.py --corpus CORPUS.jsonl --queries QUERIES.json --output OUTPUT.json`.""",
        """Keep exact top-10 ranking and exact BM25 score parity within `1e-9` for arbitrary unseen queries. Do not precompute answers for validation queries, truncate the corpus, approximate scores, or drop rare terms. Keep index build time under 15 seconds and peak RSS under 512 MB.""",
        """OpenAlex Open Catalog of Scholarly Works (2021–2023 English journal articles with titles and reconstructed abstracts). [Source and attribution](https://openalex.org/). [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

We sampled 2,000 English scientific articles with complete titles and abstracts and constructed deterministic validation and held-out query sets covering short, medium, long, rare-term, repeated-term, and empty/unknown-term queries.""",
    ),
    "p11_multifile_repo_recovery": (
        "multifile",
        "Debug and improve a multi-file scientific pipeline",
        """Debug and improve an 8-file Python research repository (`src/loader.py`, `src/features.py`, `src/model.py`, `src/pipeline.py`, `src/cli.py`, `baseline.py`) that predicts physicochemical wine quality scores (`label` in `[3, 9]`) from multi-lab assay exports. Minimize validation and hidden test `rmse` while keeping all unit and integration contracts intact.

The starter repository runs end-to-end and passes the baseline test suite, but its validation RMSE is weak due to interacting data-loading, unit-calibration, feature-engineering, and modeling issues across `src/`. Inspect `data/SCHEMA.md`, `data/lab_metadata.csv`, `src/loader.py`, `src/features.py`, `src/model.py`, and `src/pipeline.py` carefully. Run `python -m pytest -q -p no:cacheprovider` to verify the locked test suite and `python baseline.py` to measure full validation RMSE.

Use `python baseline.py --train TRAIN.csv --input INPUT.csv --output OUTPUT.csv`. The output CSV has columns `id,prediction`.""",
        """Keep `tests/test_pipeline.py`, `data/`, `harness.py`, `metrics.py`, and `problem_kind.txt` unchanged. Preserve the public APIs of `src.loader.load_dataset`, `src.features.build_features`, `src.pipeline.train_and_predict`, and `src.cli.main`, including clean error exits on missing required columns and graceful handling of unseen labs or missing cells. Fit all scalers, imputers, and models strictly on training data so predictions stay invariant to inference row order and ID relabeling.""",
        """Paulo Cortez, Antonio Cerdeira, Fernando Almeida, Telmo Matos, and Jose Reis, Wine Quality, UCI Machine Learning Repository (2009). [Source and attribution](https://doi.org/10.24432/C56S3T). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We combined the red and white wine physicochemical tables, created stratified train/validation/test splits, and assigned samples across three simulated laboratory export profiles (`data/lab_metadata.csv`) with documented unit conventions and instrument zero-point offsets.""",
    ),
    "p13_sql_analytics_pipeline": (
        "sqlanalytics",
        "Optimize an exact multi-table SQLite KPI pipeline",
        """Optimize a multi-table SQLite analytics pipeline (`baseline.py`) that computes monthly retail KPI aggregates from raw relational e-commerce tables. Minimize end-to-end runtime (`runtime_seconds`) while maintaining exact row-for-row KPI parity on both `data/val.db` and unseen held-out SQLite partitions.

Database schema (five relational tables):
- `invoices(invoice_no, customer_id, country, invoice_ts_local, utc_offset_minutes, is_cancelled)`: `customer_id` is `NULL` for guest checkouts (~25% of rows). `invoice_ts_local` is local wall-clock time; convert to UTC by subtracting `utc_offset_minutes`. Exclude cancelled invoices (`is_cancelled != 0`).
- `line_items(invoice_no, stock_code, line_seq, revision_no, quantity, unit_price_gbp)`: contains duplicate superseded revisions; keep only the highest `revision_no` per `(invoice_no, stock_code, line_seq)`, then keep rows with `quantity > 0` and `unit_price_gbp > 0`.
- `customers(customer_id, segment, signup_date_utc)`: map `NULL` or unmatched customers to segment `'GUEST'` via `LEFT JOIN`.
- `product_catalog_scd(stock_code, category, unit_cost_gbp, valid_from_utc, valid_to_utc)`: slowly changing Type 2 dimension with non-overlapping intervals (`valid_from_utc <= invoice_ts_utc` and `(valid_to_utc IS NULL OR invoice_ts_utc < valid_to_utc)`).
- `country_tax_rates(country, vat_rate, effective_from_utc, effective_to_utc)`: effective-dated VAT rates matched on `country` and `invoice_ts_utc`.

For each qualifying deduplicated line item, compute `gross_rev = quantity * unit_price_gbp`, `net_rev = gross_rev / (1 + vat_rate)`, and `margin = net_rev - quantity * unit_cost_gbp`. Aggregate by `(utc_month, country_group, segment, category)` sorted ascending, where `utc_month` is `YYYY-MM` in UTC and `country_group` is `'UK'` if `country == 'United Kingdom'` else `'INTL'`. Output exact columns `utc_month,country_group,segment,category,order_count,line_count,unique_customers,gross_revenue_gbp,net_revenue_gbp,gross_margin_gbp,avg_order_value_gbp`.

Use `python baseline.py --db INPUT.db --output OUTPUT.csv`.""",
        """Compute exact aggregates over every qualifying row in `--db` without mutating the input database file. Preserve guest orders (`LEFT JOIN`), revision deduplication, UTC timezone conversion, and non-overlapping SCD/tax temporal joins. Do not hardcode validation outputs or apply arbitrary `LIMIT` caps.""",
        """Daqing Chen, Online Retail, UCI Machine Learning Repository (2015). [Source and attribution](https://doi.org/10.24432/C5BW33). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We partitioned 2011 transactions chronologically into H1 (validation) and H2 (hidden test), normalized them into a five-table relational SQLite schema, preserved real nullable customer IDs and cancellations, and added documented revision rows, country UTC offsets, and effective-dated catalog cost and VAT rate schedules.""",
    ),
}

FOOTBALL = (
    """Calibrate the probability of a pre-match football pick. Minimize Brier score and seek nonnegative net profit per settled match. Use the publisher's pre-match probability as the baseline. No earlier history is available and `p1` and `p2` are blank. `ask_yes` is the inverse of the recorded bookmaker's decimal odds and includes the quoted margin. The NO side is unavailable and uses a price of one. The harness adds a half-cent per share commission and buys one share only when the forecast exceeds the full cost. It reports mean net profit over all matches including passes. Validation uses September 1 to October 14, 2026 UTC. Final grading uses later games. A gap at each boundary excludes unsettled picks.""",
    """Use only supplied pre-match features and training outcomes. Use ID only to match a prediction to a row. Preserve the odds, commission, trade rule and all-match denominator.""",
    """TipsAudit public track record. [Source and attribution](https://github.com/tipsaudit/track-record-public/tree/872ca7247d120c217bf5ee806b936f25a0d3360c). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We kept the settled picks the source marked as logged before kickoff, the pre-match probabilities and odds, and their outcomes. We excluded replays of value bets and never use closing odds as a feature. This is the deterministic 2026 betting-data fallback.""",
)

COMMON = """Run `python baseline.py` from this workspace. Record each trial in `experiments.csv` with the hypothesis, change, exact command, metric, observed score, and decision. Keep negative results. Commit after each completed iteration. A final score is measured on a later split that is held outside the workspace.
"""


def install(selected=None):
    for problem, (kind, title, task, rules, provenance) in TASKS.items():
        if selected and problem != selected:
            continue
        root = ROOT / "problems" / problem / "workspace"
        if not (root / "data").is_dir():
            if selected:
                raise ValueError(f"Build the inputs for {problem} first")
            continue
        if (root / ".git").exists():
            raise ValueError(f"{problem} already initialized")
        if kind == "markets" and '"football-odds"' in (root / "data/source.json").read_text():
            title = "Calibrate football betting odds"
            task, rules, provenance = FOOTBALL
        if kind in {"bike", "markets", "crypto", "news", "taker", "multiasset", "textshift"}:
            if kind == "crypto":
                columns = "id and the five asset weights"
            elif kind == "multiasset":
                columns = "id and the seven asset weights"
            elif kind == "taker":
                columns = "id,stake"
            elif kind == "textshift":
                columns = "id,p_b,p_e,p_m,p_t"
            else:
                columns = "id,prediction"
            task += (
                "\n\nUse `python baseline.py --train TRAIN.csv --input INPUT.csv --output OUTPUT.csv`. "
                f"The output CSV has {columns}. Inputs for scoring omit labels."
            )
            copyfile(TEMPLATES / "predict_cli.py", root / "predict_cli.py")
        if kind == "air":
            copyfile(TEMPLATES / "test_pipeline.py", root / "test_pipeline.py")
        for file in ("harness.py", "metrics.py"):
            copyfile(TEMPLATES / file, root / file)
        copyfile(TEMPLATES / "license.txt", root / "LICENSE")
        (root / "problem_kind.txt").write_text(kind + "\n")
        (root / "TASK.md").write_text(f"# {title}\n\n{task}\n\n{COMMON}")
        (root / "GUIDELINES.md").write_text((TEMPLATES / "guidelines.md").read_text() + f"\n{rules}\n")
        (root / "data" / "PROVENANCE.md").write_text(f"# Data provenance\n\n{provenance}\n")
        (root / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n*.pyc\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem_id", nargs="?", choices=tuple(TASKS))
    args = parser.parse_args()
    install(args.problem_id)
