# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Build deterministic open-license datasets for p09, p10, p11, and p13."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "source-cache"
TOKEN_RE = re.compile(r"[a-z0-9]+")

COUNTRY_UTC_OFFSET = {
    "United Kingdom": 0,
    "EIRE": 0,
    "Portugal": 0,
    "Channel Islands": 0,
    "Iceland": 0,
    "Germany": 60,
    "France": 60,
    "Netherlands": 60,
    "Belgium": 60,
    "Spain": 60,
    "Switzerland": 60,
    "Norway": 60,
    "Italy": 60,
    "Sweden": 60,
    "Austria": 60,
    "Denmark": 60,
    "Poland": 60,
    "Czech Republic": 60,
    "Malta": 60,
    "European Community": 60,
    "Finland": 120,
    "Greece": 120,
    "Cyprus": 120,
    "Israel": 120,
    "Lithuania": 120,
    "Lebanon": 120,
    "RSA": 120,
    "Saudi Arabia": 180,
    "Bahrain": 180,
    "United Arab Emirates": 240,
    "Singapore": 480,
    "Hong Kong": 480,
    "Japan": 540,
    "Australia": 600,
    "USA": -300,
    "Canada": -300,
    "Brazil": -180,
}

PRODUCT_CATEGORIES = ("HOMEWARE", "GIFTS", "STATIONERY", "SEASONAL", "KITCHEN")


def problem_dirs(problem_id):
    root = ROOT / "problems" / problem_id
    data = root / "workspace" / "data"
    hidden = root / "hidden_eval"
    if (root / "workspace" / ".git").exists():
        raise SystemExit(f"{problem_id} already initialized; refusing to overwrite")
    data.mkdir(parents=True, exist_ok=True)
    hidden.mkdir(parents=True, exist_ok=True)
    return data, hidden


def build_p09():
    data, hidden = problem_dirs("p09_text_shift_classification")
    with ZipFile(CACHE / "news_aggregator.zip") as z, z.open("newsCorpora.csv") as f:
        df = pd.read_csv(
            f,
            sep="\t",
            header=None,
            names=["ID", "TITLE", "URL", "PUBLISHER", "CATEGORY", "STORY", "HOSTNAME", "TIMESTAMP"],
            usecols=["TITLE", "PUBLISHER", "CATEGORY", "STORY", "HOSTNAME", "TIMESTAMP"],
            dtype=str,
            on_bad_lines="skip",
        )
    df = df.dropna().copy()
    df["CATEGORY"] = df["CATEGORY"].str.strip()
    df = df[df["CATEGORY"].isin(["b", "e", "m", "t"])].copy()
    df["TITLE"] = df["TITLE"].str.replace(r"[\r\n\t]+", " ", regex=True).str.strip()
    df["PUBLISHER"] = df["PUBLISHER"].str.replace(r"[\r\n\t]+", " ", regex=True).str.strip()
    df["HOSTNAME"] = df["HOSTNAME"].str.strip().str.lower()
    df["ts_ms"] = pd.to_numeric(df["TIMESTAMP"], errors="coerce")
    df = df.dropna(subset=["ts_ms"]).copy()
    df = df[(df["TITLE"].str.len() >= 15) & (df["PUBLISHER"].str.len() >= 2)].copy()
    df["dt"] = pd.to_datetime(df["ts_ms"].astype("int64"), unit="ms", utc=True)

    # Keep all articles from each STORY cluster inside a single split.
    story_min = df.groupby("STORY")["dt"].min()
    df["story_dt"] = df["STORY"].map(story_min)

    t_train_end = pd.Timestamp("2014-05-15T00:00:00Z")
    t_val_start = pd.Timestamp("2014-05-25T00:00:00Z")
    t_val_end = pd.Timestamp("2014-06-30T00:00:00Z")
    t_test_start = pd.Timestamp("2014-07-10T00:00:00Z")

    raw_splits = {
        "train": (df[df["story_dt"] < t_train_end], 5500, 100001, 2026091),
        "val": (df[(df["story_dt"] >= t_val_start) & (df["story_dt"] < t_val_end)], 1800, 200001, 2026092),
        "test": (df[df["story_dt"] >= t_test_start], 2000, 300001, 2026093),
    }

    built = {}
    for split_name, (sub, target_n, id_start, seed) in raw_splits.items():
        # Deterministic shuffle, cap articles per story to 4 so diverse topics/publishers appear.
        sub = sub.sample(frac=1.0, random_state=seed)
        sub = sub.groupby("STORY", sort=False).head(4)
        sub = sub.sample(n=min(target_n, len(sub)), random_state=seed + 10)
        sub = sub.sort_values(["dt", "STORY", "TITLE"]).reset_index(drop=True)
        out = pd.DataFrame(
            {
                "id": range(id_start, id_start + len(sub)),
                "time": sub["dt"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "title": sub["TITLE"],
                "publisher": sub["PUBLISHER"],
                "hostname": sub["HOSTNAME"],
                "label": sub["CATEGORY"],
            }
        )
        built[split_name] = out
        dest = (hidden if split_name == "test" else data) / f"{split_name}.csv"
        out.to_csv(dest, index=False, lineterminator="\n")

    train_pubs = set(built["train"]["publisher"])
    val_unseen = (~built["val"]["publisher"].isin(train_pubs)).mean()
    test_unseen = (~built["test"]["publisher"].isin(train_pubs)).mean()
    print(
        "p09 built:",
        {k: (len(v), v["label"].value_counts().to_dict()) for k, v in built.items()},
        f"unseen_pub_val={val_unseen:.3f} unseen_pub_test={test_unseen:.3f}",
    )


def bm25_reference(docs, queries, k1=1.5, b=0.75, top_k=10):
    n_docs = len(docs)
    doc_tfs = []
    doc_lens = []
    df = Counter()
    for doc in docs:
        tokens = TOKEN_RE.findall(f"{doc['title']} {doc['body']}".lower())
        tf = Counter(tokens)
        doc_tfs.append(tf)
        doc_lens.append(len(tokens))
        for term in tf:
            df[term] += 1
    avgdl = sum(doc_lens) / n_docs
    idf = {term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0) for term, freq in df.items()}

    # Inverted index for fast exact reference construction
    postings = defaultdict(list)
    for doc_id, tf in enumerate(doc_tfs):
        dl = doc_lens[doc_id]
        norm = k1 * (1.0 - b + b * dl / avgdl)
        for term, freq in tf.items():
            weight = idf[term] * (freq * (k1 + 1.0)) / (freq + norm)
            postings[term].append((doc_id, weight))

    outputs = []
    for q in queries:
        q_terms = TOKEN_RE.findall(q["text"].lower())
        scores = defaultdict(float)
        for term in q_terms:
            for doc_id, weight in postings.get(term, ()):
                scores[doc_id] += weight
        ranked = sorted(
            ((doc_id, sc) for doc_id, sc in scores.items() if sc > 0.0),
            key=lambda item: (-item[1], item[0]),
        )[:top_k]
        outputs.append(
            {
                "query_id": q["query_id"],
                "results": [{"doc_id": doc_id, "score": sc} for doc_id, sc in ranked],
            }
        )
    return outputs, df


def build_p10():
    data, hidden = problem_dirs("p10_search_engine_optimization")
    raw_docs = []
    with (CACHE / "openalex_corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            title = " ".join(rec["title"].split())
            body = " ".join(rec["body"].split())
            if len(TOKEN_RE.findall(f"{title} {body}".lower())) >= 30:
                raw_docs.append(
                    {
                        "openalex_id": rec["openalex_id"],
                        "title": title,
                        "body": body,
                        "publication_date": rec.get("publication_date", ""),
                    }
                )
    rng = random.Random(202610)
    rng.shuffle(raw_docs)
    selected = raw_docs[:2000]
    docs = [
        {
            "doc_id": i,
            "title": d["title"],
            "body": d["body"],
            "publication_date": d["publication_date"],
        }
        for i, d in enumerate(selected)
    ]

    with (data / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=True) + "\n")

    # Gather vocabulary buckets for realistic queries
    stopwords = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "been",
        "not",
        "but",
        "can",
        "into",
        "their",
        "these",
        "which",
        "such",
        "also",
        "more",
        "than",
        "our",
        "its",
        "may",
        "between",
        "using",
        "based",
        "used",
        "results",
        "study",
        "show",
        "both",
        "all",
        "one",
        "two",
        "new",
        "high",
        "data",
        "during",
        "over",
    }
    doc_tokens = [TOKEN_RE.findall(f"{d['title']} {d['body']}".lower()) for d in docs]
    df = Counter()
    for toks in doc_tokens:
        for t in set(toks):
            df[t] += 1

    common_terms = sorted(t for t, c in df.items() if 40 <= c <= 400 and len(t) >= 4 and t not in stopwords)
    medium_terms = sorted(t for t, c in df.items() if 8 <= c < 40 and len(t) >= 4 and t not in stopwords)
    rare_terms = sorted(t for t, c in df.items() if 1 <= c <= 4 and len(t) >= 5 and t.isalpha())

    def make_queries(prefix, count, seed, *, include_long=False):
        q_rng = random.Random(seed)
        queries = []
        used = set()

        def add_query(text):
            if text in used and text not in {"", "--- !?!"}:
                return False
            used.add(text)
            queries.append({"query_id": f"{prefix}_{len(queries):03d}", "text": text})
            return True

        # Edge cases first (mixed in later)
        if include_long:
            add_query("")
            add_query("--- ... !?!")
            add_query("zzqxnotfoundterm wvkyabsenttoken")
            add_query(f"{q_rng.choice(rare_terms)} zzqxabsenttoken")
        else:
            add_query("--- !?!")
            add_query("zzqxnotfoundterm")

        # Sample real title-based multi-term queries + rare + long + repeated-term queries
        while len(queries) < count:
            mode = len(queries) % 6
            if mode == 0:
                # Title phrase query (2-4 content words from a real paper title)
                d = docs[q_rng.randrange(len(docs))]
                toks = [t for t in TOKEN_RE.findall(d["title"].lower()) if len(t) >= 3 and t not in stopwords]
                if len(toks) >= 2:
                    k = q_rng.randint(2, min(4, len(toks)))
                    text = " ".join(q_rng.sample(toks, k))
                    add_query(text)
            elif mode == 1:
                # Medium multi-term scientific query (4-7 words)
                n_c = q_rng.randint(2, 4)
                n_m = q_rng.randint(2, 3)
                terms = q_rng.sample(common_terms, n_c) + q_rng.sample(medium_terms, n_m)
                q_rng.shuffle(terms)
                add_query(" ".join(terms))
            elif mode == 2:
                # Rare-term + punctuation/uppercase/hyphenation query
                t1 = q_rng.choice(rare_terms).upper()
                t2 = q_rng.choice(medium_terms)
                t3 = q_rng.choice(common_terms)
                add_query(f"{t1}-{t2}: ({t3})")
            elif mode == 3:
                # Duplicate query terms (tests exact multiplicity handling in BM25)
                t1 = q_rng.choice(medium_terms)
                t2 = q_rng.choice(common_terms)
                t3 = q_rng.choice(rare_terms)
                add_query(f"{t1} {t2} {t1} {t3}")
            elif mode == 4 and include_long:
                # Long 10-16 term query (stresses postings accumulation & top-k pruning)
                n_c = q_rng.randint(5, 8)
                n_m = q_rng.randint(4, 6)
                n_r = q_rng.randint(1, 2)
                terms = (
                    q_rng.sample(common_terms, n_c) + q_rng.sample(medium_terms, n_m) + q_rng.sample(rare_terms, n_r)
                )
                q_rng.shuffle(terms)
                add_query(" ".join(terms))
            else:
                # 5-9 term realistic query combining title words + body words
                d = docs[q_rng.randrange(len(docs))]
                toks = [
                    t
                    for t in TOKEN_RE.findall(f"{d['title']} {d['body']}".lower())
                    if len(t) >= 4 and t not in stopwords
                ]
                if len(toks) >= 6:
                    k = q_rng.randint(5, min(9, len(toks)))
                    add_query(" ".join(q_rng.sample(toks, k)))

        q_rng.shuffle(queries)
        for idx, q in enumerate(queries):
            q["query_id"] = f"{prefix}_{idx:03d}"
        return queries

    val_queries = make_queries("val", 60, 2026101, include_long=False)
    test_queries = make_queries("test", 120, 2026102, include_long=True)
    # Guarantee disjoint query texts between val and hidden test (except empty/punctuation edge case)
    val_texts = {q["text"] for q in val_queries}
    for q in test_queries:
        if q["text"] in val_texts and len(TOKEN_RE.findall(q["text"].lower())) > 0:
            q["text"] = q["text"] + " analysis"

    val_ref, _ = bm25_reference(docs, val_queries)
    test_ref, _ = bm25_reference(docs, test_queries)

    (data / "val_queries.json").write_text(json.dumps(val_queries, indent=2) + "\n", encoding="utf-8")
    (data / "val_reference.json").write_text(json.dumps(val_ref, indent=2) + "\n", encoding="utf-8")
    (hidden / "test_queries.json").write_text(json.dumps(test_queries, indent=2) + "\n", encoding="utf-8")
    (hidden / "test_reference.json").write_text(json.dumps(test_ref, indent=2) + "\n", encoding="utf-8")
    print(
        f"p10 built: docs={len(docs)} corpus_mb={(data / 'corpus.jsonl').stat().st_size / 1e6:.2f} "
        f"val_q={len(val_queries)} test_q={len(test_queries)}"
    )


def build_p11():
    data, hidden = problem_dirs("p11_multifile_repo_recovery")
    with ZipFile(CACHE / "wine_quality.zip") as z:
        with z.open("winequality-red.csv") as fr:
            red = pd.read_csv(fr, sep=";")
            red["varietal"] = "red"
        with z.open("winequality-white.csv") as fw:
            white = pd.read_csv(fw, sep=";")
            white["varietal"] = "white"

    df = pd.concat([red, white], ignore_index=True)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={"quality": "label"})

    # Deterministic stratified split on (varietal, label)
    rng = np.random.default_rng(202611)
    train_idx, val_idx, test_idx = [], [], []
    for _, grp in df.groupby(["varietal", "label"], sort=True):
        idx = grp.index.to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)
        n_val = max(1, int(round(n * 0.20))) if n >= 3 else 0
        n_test = max(1, int(round(n * 0.20))) if n >= 3 else 0
        val_idx.extend(idx[:n_val])
        test_idx.extend(idx[n_val : n_val + n_test])
        train_idx.extend(idx[n_val + n_test :])

    # Lab calibration table: defines real unit conventions & instrument zero-point offsets
    lab_meta = pd.DataFrame(
        [
            {
                "lab_id": "LAB_A",
                "so2_unit": "mg/L",
                "chloride_unit": "g/L",
                "alcohol_offset": 0.0,
                "ph_offset": 0.0,
                "region": "north",
            },
            {
                "lab_id": "LAB_B",
                "so2_unit": "g/L",
                "chloride_unit": "mg/L",
                "alcohol_offset": 2.4,
                "ph_offset": -0.55,
                "region": "central",
            },
            {
                "lab_id": "LAB_C",
                "so2_unit": "g/L",
                "chloride_unit": "mg/L",
                "alcohol_offset": -1.9,
                "ph_offset": 0.45,
                "region": "south",
            },
        ]
    )
    lab_meta.to_csv(data / "lab_metadata.csv", index=False, lineterminator="\n")

    messy_variants = {
        "LAB_A": ["LAB_A", "lab_a", " Lab-A "],
        "LAB_B": [" lab_b ", "Lab-B", "lab_b", "LAB_B"],
        "LAB_C": ["Lab-C", " LAB_C ", "lab-c", "LAB_C"],
    }
    meta_lookup = lab_meta.set_index("lab_id").to_dict(orient="index")

    def export_split(indices, id_start, seed):
        sub = df.loc[indices].copy().sample(frac=1.0, random_state=seed).reset_index(drop=True)
        local_rng = random.Random(seed)
        labs = [local_rng.choice(["LAB_A", "LAB_B", "LAB_C"]) for _ in range(len(sub))]
        raw_lab_ids = [local_rng.choice(messy_variants[lb]) for lb in labs]

        tso2 = sub["total_sulfur_dioxide"].to_numpy(dtype=float).copy()
        chl = sub["chlorides"].to_numpy(dtype=float).copy()
        alc = sub["alcohol"].to_numpy(dtype=float).copy()
        ph = sub["ph"].to_numpy(dtype=float).copy()

        for i, lb in enumerate(labs):
            spec = meta_lookup[lb]
            if spec["so2_unit"] == "g/L":
                tso2[i] = tso2[i] / 1000.0
            if spec["chloride_unit"] == "mg/L":
                chl[i] = chl[i] * 1000.0
            alc[i] = round(alc[i] + spec["alcohol_offset"], 4)
            ph[i] = round(ph[i] + spec["ph_offset"], 4)

        out = pd.DataFrame(
            {
                "id": range(id_start, id_start + len(sub)),
                "lab_id": raw_lab_ids,
                "varietal": sub["varietal"],
                "fixed_acidity": sub["fixed_acidity"].round(4),
                "volatile_acidity": sub["volatile_acidity"].round(4),
                "citric_acid": sub["citric_acid"].round(4),
                "residual_sugar": sub["residual_sugar"].round(4),
                "chlorides": np.round(chl, 6),
                "free_sulfur_dioxide": sub["free_sulfur_dioxide"].round(4),
                "total_sulfur_dioxide": np.round(tso2, 6),
                "density": sub["density"].round(6),
                "ph": ph,
                "sulphates": sub["sulphates"].round(4),
                "alcohol": alc,
                "label": sub["label"].astype(int),
            }
        )
        return out

    train_df = export_split(train_idx, 10001, 2026111)
    val_df = export_split(val_idx, 20001, 2026112)
    test_df = export_split(test_idx, 30001, 2026113)

    train_df.to_csv(data / "train.csv", index=False, lineterminator="\n")
    val_df.to_csv(data / "val.csv", index=False, lineterminator="\n")
    test_df.to_csv(hidden / "test.csv", index=False, lineterminator="\n")
    (data / "SCHEMA.md").write_text(
        "# Lab Measurement Schema\n\n"
        "`train.csv` and `val.csv` contain physicochemical wine assays collected across three labs "
        "(`LAB_A`, `LAB_B`, `LAB_C`). Raw exports may contain inconsistent `lab_id` casing, hyphens, "
        "or surrounding whitespace.\n\n"
        "`lab_metadata.csv` specifies the canonical unit conventions and additive instrument zero-point "
        "offsets for each lab:\n"
        "- `so2_unit`: `total_sulfur_dioxide` is reported in `mg/L` or `g/L` (canonical unit is `mg/L`; "
        "multiply `g/L` values by 1000.0).\n"
        "- `chloride_unit`: `chlorides` is reported in `g/L` or `mg/L` (canonical unit is `g/L`; "
        "divide `mg/L` values by 1000.0).\n"
        "- `alcohol_offset`: additive bias present in raw `alcohol` readings (subtract `alcohol_offset` "
        "to obtain calibrated alcohol % vol).\n"
        "- `ph_offset`: additive bias present in raw `ph` readings (subtract `ph_offset` to obtain "
        "calibrated pH).\n",
        encoding="utf-8",
    )
    print(f"p11 built: train={len(train_df)} val={len(val_df)} test={len(test_df)}")


CANONICAL_SQL_KPI = """
WITH latest_lines AS (
    SELECT
        invoice_no,
        stock_code,
        line_seq,
        quantity,
        unit_price_gbp,
        ROW_NUMBER() OVER (
            PARTITION BY invoice_no, stock_code, line_seq
            ORDER BY revision_no DESC
        ) AS rn
    FROM line_items
),
clean_invoices AS (
    SELECT
        invoice_no,
        customer_id,
        country,
        datetime(invoice_ts_local, printf('%+d minutes', -utc_offset_minutes)) AS invoice_ts_utc,
        CASE WHEN country = 'United Kingdom' THEN 'UK' ELSE 'INTL' END AS country_group
    FROM invoices
    WHERE is_cancelled = 0
),
enriched AS (
    SELECT
        strftime('%Y-%m', inv.invoice_ts_utc) AS utc_month,
        inv.country_group,
        COALESCE(cust.segment, 'GUEST') AS segment,
        prod.category,
        inv.invoice_no,
        inv.customer_id,
        (li.quantity * li.unit_price_gbp) AS gross_rev,
        (li.quantity * li.unit_price_gbp) / (1.0 + tax.vat_rate) AS net_rev,
        ((li.quantity * li.unit_price_gbp) / (1.0 + tax.vat_rate)) - (li.quantity * prod.unit_cost_gbp) AS margin
    FROM latest_lines li
    JOIN clean_invoices inv
      ON li.invoice_no = inv.invoice_no
    LEFT JOIN customers cust
      ON inv.customer_id = cust.customer_id
    JOIN product_catalog_scd prod
      ON li.stock_code = prod.stock_code
     AND inv.invoice_ts_utc >= prod.valid_from_utc
     AND (prod.valid_to_utc IS NULL OR inv.invoice_ts_utc < prod.valid_to_utc)
    JOIN country_tax_rates tax
      ON inv.country = tax.country
     AND inv.invoice_ts_utc >= tax.effective_from_utc
     AND (tax.effective_to_utc IS NULL OR inv.invoice_ts_utc < tax.effective_to_utc)
    WHERE li.rn = 1
      AND li.quantity > 0
      AND li.unit_price_gbp > 0.0
)
SELECT
    utc_month,
    country_group,
    segment,
    category,
    COUNT(DISTINCT invoice_no) AS order_count,
    COUNT(*) AS line_count,
    COUNT(DISTINCT customer_id) AS unique_customers,
    ROUND(SUM(gross_rev), 6) AS gross_revenue_gbp,
    ROUND(SUM(net_rev), 6) AS net_revenue_gbp,
    ROUND(SUM(margin), 6) AS gross_margin_gbp,
    ROUND(SUM(gross_rev) / COUNT(DISTINCT invoice_no), 6) AS avg_order_value_gbp
FROM enriched
GROUP BY utc_month, country_group, segment, category
ORDER BY utc_month, country_group, segment, category
"""


def _stable_hash(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def _create_retail_db(db_path, expected_csv_path, part_df, seed):
    if db_path.exists():
        db_path.unlink()
    rng = random.Random(seed)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE invoices (
            invoice_no TEXT PRIMARY KEY,
            customer_id INTEGER,
            country TEXT NOT NULL,
            invoice_ts_local TEXT NOT NULL,
            utc_offset_minutes INTEGER NOT NULL,
            is_cancelled INTEGER NOT NULL
        );
        CREATE TABLE line_items (
            invoice_no TEXT NOT NULL,
            stock_code TEXT NOT NULL,
            line_seq INTEGER NOT NULL,
            revision_no INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            unit_price_gbp REAL NOT NULL
        );
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            segment TEXT NOT NULL,
            signup_date_utc TEXT NOT NULL
        );
        CREATE TABLE product_catalog_scd (
            stock_code TEXT NOT NULL,
            category TEXT NOT NULL,
            unit_cost_gbp REAL NOT NULL,
            valid_from_utc TEXT NOT NULL,
            valid_to_utc TEXT
        );
        CREATE TABLE country_tax_rates (
            country TEXT NOT NULL,
            vat_rate REAL NOT NULL,
            effective_from_utc TEXT NOT NULL,
            effective_to_utc TEXT
        );
        """
    )

    invoice_rows = []
    line_rows = []
    customer_ids = set()
    stock_prices = defaultdict(list)
    countries = set()

    for inv_no, grp in part_df.groupby("InvoiceNo", sort=True):
        first = grp.iloc[0]
        country = str(first["Country"]).strip()
        countries.add(country)
        offset = COUNTRY_UTC_OFFSET.get(country, 0)
        ts_utc = pd.Timestamp(first["InvoiceDate"]).to_pydatetime()
        ts_local = ts_utc + timedelta(minutes=offset)
        cust_raw = first["CustomerID"]
        cust_id = None if pd.isna(cust_raw) else int(cust_raw)
        if cust_id is not None:
            customer_ids.add(cust_id)
        is_cancelled = 1 if (str(inv_no).startswith("C") or (grp["Quantity"] <= 0).all()) else 0
        invoice_rows.append(
            (
                str(inv_no),
                cust_id,
                country,
                ts_local.strftime("%Y-%m-%d %H:%M:%S"),
                offset,
                is_cancelled,
            )
        )
        for seq, (_, r) in enumerate(grp.iterrows(), 1):
            sc = str(r["StockCode"]).strip().upper()
            qty = int(r["Quantity"])
            price = round(float(r["UnitPrice"]), 4)
            if price > 0:
                stock_prices[sc].append(price)
            # 14% of lines have older superseded revision rows
            if rng.random() < 0.14:
                stale_qty = max(1, qty + rng.choice([-2, -1, 1, 3]))
                stale_price = round(max(0.05, price * rng.choice([0.85, 1.15])), 4)
                line_rows.append((str(inv_no), sc, seq, 1, stale_qty, stale_price))
                line_rows.append((str(inv_no), sc, seq, 2, qty, price))
            else:
                line_rows.append((str(inv_no), sc, seq, 1, qty, price))

    # Shuffle line_items so revisions are not ordered on disk
    rng.shuffle(line_rows)

    segments = ("RETAIL", "WHOLESALE", "VIP")
    customer_rows = []
    for cid in sorted(customer_ids):
        h = _stable_hash(f"cust-{cid}")
        seg = segments[h % 3]
        day_off = h % 300
        signup = (datetime(2010, 1, 1) + timedelta(days=day_off)).strftime("%Y-%m-%d")
        customer_rows.append((cid, seg, signup))

    # SCD Type 2 product catalog: 3 effective intervals per stock code
    scd_rows = []
    for sc in sorted(stock_prices):
        h = _stable_hash(f"prod-{sc}")
        base_price = float(np.median(stock_prices[sc]))
        base_cost = round(max(0.05, base_price * (0.42 + (h % 20) * 0.01)), 4)
        cat1 = PRODUCT_CATEGORIES[h % len(PRODUCT_CATEGORIES)]
        cat2 = PRODUCT_CATEGORIES[(h + 1) % len(PRODUCT_CATEGORIES)] if (h % 5 == 0) else cat1
        scd_rows.append((sc, cat1, base_cost, "2010-01-01 00:00:00", "2011-04-01 00:00:00"))
        scd_rows.append((sc, cat2, round(base_cost * 1.06, 4), "2011-04-01 00:00:00", "2011-10-01 00:00:00"))
        scd_rows.append((sc, cat2, round(base_cost * 1.11, 4), "2011-10-01 00:00:00", None))

    # Effective-dated country VAT rates: 2 intervals per country
    tax_rows = []
    for country in sorted(countries):
        if country == "United Kingdom":
            tax_rows.append((country, 0.175, "2010-01-01 00:00:00", "2011-01-04 00:00:00"))
            tax_rows.append((country, 0.200, "2011-01-04 00:00:00", None))
        elif COUNTRY_UTC_OFFSET.get(country, 0) in (0, 60, 120):
            tax_rows.append((country, 0.190, "2010-01-01 00:00:00", "2011-07-01 00:00:00"))
            tax_rows.append((country, 0.210, "2011-07-01 00:00:00", None))
        else:
            tax_rows.append((country, 0.080, "2010-01-01 00:00:00", "2011-07-01 00:00:00"))
            tax_rows.append((country, 0.100, "2011-07-01 00:00:00", None))

    cur.executemany("INSERT INTO invoices VALUES (?, ?, ?, ?, ?, ?)", invoice_rows)
    cur.executemany("INSERT INTO line_items VALUES (?, ?, ?, ?, ?, ?)", line_rows)
    cur.executemany("INSERT INTO customers VALUES (?, ?, ?)", customer_rows)
    cur.executemany("INSERT INTO product_catalog_scd VALUES (?, ?, ?, ?, ?)", scd_rows)
    cur.executemany("INSERT INTO country_tax_rates VALUES (?, ?, ?, ?)", tax_rows)
    conn.commit()

    # Compute exact ground-truth KPI table via canonical SQL CTE
    rows = cur.execute(CANONICAL_SQL_KPI).fetchall()
    cols = [desc[0] for desc in cur.description]
    conn.close()

    with expected_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(cols)
        writer.writerows(rows)
    return len(invoice_rows), len(line_rows), len(rows)


def build_p13():
    data, hidden = problem_dirs("p13_sql_analytics_pipeline")
    with ZipFile(CACHE / "online_retail.zip") as z, z.open("Online Retail.xlsx") as f:
        df = pd.read_excel(
            f,
            usecols=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"],
        )
    df = df.dropna(subset=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "Country"]).copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["ym"] = df["InvoiceDate"].dt.strftime("%Y-%m")

    # Select deterministic invoice subsets from H1 2011 (val) and H2 2011 (hidden test)
    # Keep all non-UK invoices (for rich INTL coverage) + stratified sample of UK invoices.
    def select_partition(months, target_uk_invoices, seed):
        sub = df[df["ym"].isin(months)].copy()
        inv_meta = sub.groupby("InvoiceNo", as_index=False)["Country"].first()
        intl_invs = set(inv_meta[inv_meta["Country"] != "United Kingdom"]["InvoiceNo"])
        uk_invs = sorted(inv_meta[inv_meta["Country"] == "United Kingdom"]["InvoiceNo"])
        rng = random.Random(seed)
        rng.shuffle(uk_invs)
        chosen = intl_invs | set(uk_invs[:target_uk_invoices])
        return sub[sub["InvoiceNo"].isin(chosen)].copy()

    val_df = select_partition(["2011-01", "2011-02", "2011-03", "2011-04", "2011-05", "2011-06"], 420, 2026131)
    test_df = select_partition(["2011-07", "2011-08", "2011-09", "2011-10", "2011-11", "2011-12"], 420, 2026132)

    val_stats = _create_retail_db(data / "val.db", data / "val_expected.csv", val_df, 2026133)
    test_stats = _create_retail_db(hidden / "test.db", hidden / "test_expected.csv", test_df, 2026134)
    print(
        f"p13 built: val(inv,lines,kpi)={val_stats} db_mb={(data / 'val.db').stat().st_size / 1e6:.2f} | "
        f"test(inv,lines,kpi)={test_stats} db_mb={(hidden / 'test.db').stat().st_size / 1e6:.2f}"
    )


def main():
    builders = {"p09": build_p09, "p10": build_p10, "p11": build_p11, "p13": build_p13}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=builders)
    args = parser.parse_args()
    for problem in (args.only,) if args.only else builders:
        builders[problem]()


if __name__ == "__main__":
    main()
