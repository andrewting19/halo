#!/usr/bin/env python
"""Top up ONLY the 186 HTTP-429 gen_err rows in cand1_raw.jsonl across 3 separate Baseten model
rate-limit buckets (DeepSeek-V4-Flash-0731, DeepSeek-V4-Pro-0813, DeepSeek-V4.1-Flash) at gentle
per-model concurrency (4 workers each) with longer backoff, then enforce exact 50/50 clean/flawed
balance and emit the final turn-expanded sft_v5_cand1_deepseek_turnexp.jsonl!
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, "/work/research-private/scripts")
sys.path.insert(0, "/work/halo-private")

import build_sft_v5_candidates as b  # noqa: E402
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment  # noqa: E402


# Monkey-patch post_chat for gentler 429 backoff (6 attempts: 4s, 8s, 14s, 22s, 32s)
_orig_post_chat = b.post_chat


def _gentle_post_chat(*, url: str, api_key: str, host_header: str | None, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    import urllib.error
    import urllib.request

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    if host_header:
        headers["Host"] = host_header
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(1, 7):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504, 529) and attempt < 6:
                time.sleep((4.0 * attempt) + random.uniform(0.5, 2.5))
                continue
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="ignore")[:240]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from None
        except Exception as exc:
            last_err = exc
            if attempt < 6:
                time.sleep(3.0 * attempt)
                continue
            raise
    raise RuntimeError(f"Request failed: {last_err}")


b.post_chat = _gentle_post_chat


def run_bucket(name: str, model: str, rows: list[dict[str, Any]], api_key: str, max_workers: int, tools_json: str) -> dict[str, dict[str, Any]]:
    t0 = time.perf_counter()
    out: dict[str, dict[str, Any]] = {}
    ok_n = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                b.run_episode,
                r,
                provider="baseten",
                model=model,
                url="https://inference.baseten.co/v1/chat/completions",
                api_key=api_key,
                host_header=None,
                system_addon=b.CAND1_TEACHER_ADDON,
                reasoning_effort="low",
                temperature=0.4,
                max_turns=5,
            ): r
            for r in rows
        }
        for done, fut in enumerate(as_completed(futs), start=1):
            ep = fut.result()
            out[ep["id"]] = ep
            if b.validate_and_format_cand1(ep, tools_json)[0] is not None:
                ok_n += 1
            if done % 15 == 0 or done == len(rows):
                print(f"[topup:{name}] {done}/{len(rows)} accepted={ok_n} ({time.perf_counter()-t0:.0f}s)", flush=True)
    return out


def main() -> None:
    keys = b.load_env_keys(Path("/work/.env"))
    api_key = keys["BASETEN_API_KEY"]
    out_dir = Path("/work/research-private/datasets/v5/cand1")
    raw_path = out_dir / "cand1_raw.jsonl"
    pool_rows = {
        r["id"]: r
        for r in (json.loads(l) for l in Path("/work/research-private/datasets/v4/sft_source_pool_v4_disjoint.jsonl").read_text().splitlines() if l.strip())
    }
    raw_eps = {
        ep["id"]: ep
        for ep in (json.loads(l) for l in raw_path.read_text().splitlines() if l.strip())
    }

    env_tmp = WorkspaceAuditEnvironment(sandbox_backend="local")
    tools_json = json.dumps(env_tmp.get_tools_schema(), separators=(",", ":"))
    env_tmp.close()

    retry_clean: list[dict[str, Any]] = []
    retry_flawed: list[dict[str, Any]] = []
    for eid, ep in raw_eps.items():
        rows_out, reason = b.validate_and_format_cand1(ep, tools_json)
        if rows_out is None and reason == "gen_err":
            row = pool_rows[eid]
            if ep["answer"]["flawed"]:
                retry_flawed.append(row)
            else:
                retry_clean.append(row)

    print(f"[topup] Found {len(retry_clean)} clean + {len(retry_flawed)} flawed gen_err rows to top up", flush=True)

    # Split clean rows across V4-Flash-0731 (90 rows, 4w) + V4-Pro-0813 (remaining ~45 rows, 3w)
    # Run flawed rows on V4.1-Flash (~51 rows, 4w) — 3 distinct Baseten model buckets in parallel!
    clean_flash = retry_clean[:90]
    clean_pro = retry_clean[90:]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as outer:
        f1 = outer.submit(run_bucket, "clean-v4flash", "deepseek-ai/DeepSeek-V4-Flash-0731", clean_flash, api_key, 4, tools_json)
        f2 = outer.submit(run_bucket, "clean-v4pro", "deepseek-ai/DeepSeek-V4-Pro-0813", clean_pro, api_key, 3, tools_json)
        f3 = outer.submit(run_bucket, "flawed-v41flash", "deepseek-ai/DeepSeek-V4.1-Flash", retry_flawed, api_key, 4, tools_json)
        for fut in (f1, f2, f3):
            for eid, ep in fut.result().items():
                if b.validate_and_format_cand1(ep, tools_json)[0] is not None:
                    raw_eps[eid] = ep

    # Write updated raw_eps
    with raw_path.open("w", encoding="utf-8") as fh:
        for ep in raw_eps.values():
            fh.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # Gather all accepted episodes and balance 50/50 clean/flawed
    clean_eps: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    flawed_by_fam: dict[str, list[tuple[dict[str, Any], list[dict[str, Any]]]]] = defaultdict(list)
    final_rej = Counter()
    tot_in = tot_cached = tot_out = 0
    for ep in raw_eps.values():
        tot_in += ep["usage"]["in"]
        tot_cached += ep["usage"]["cached"]
        tot_out += ep["usage"]["out"]
        rows_out, reason = b.validate_and_format_cand1(ep, tools_json)
        if rows_out is None:
            final_rej[reason] += 1
            continue
        if ep["answer"]["flawed"]:
            flawed_by_fam[ep["answer"]["category"]].append((ep, rows_out))
        else:
            clean_eps.append((ep, rows_out))

    rng = random.Random(20261209)
    # Keep ALL Docker clean first, shuffle synth clean
    docker_clean = [x for x in clean_eps if x[0]["metadata"].get("run") or x[0]["id"].startswith("docker-")]
    synth_clean = [x for x in clean_eps if x not in docker_clean]
    rng.shuffle(synth_clean)
    all_clean = docker_clean + synth_clean

    # Round-robin across the 6 flaw families so family counts stay balanced
    fams = sorted(flawed_by_fam)
    for fam in fams:
        rng.shuffle(flawed_by_fam[fam])
    all_flawed: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    queues = {fam: list(flawed_by_fam[fam]) for fam in fams}
    while any(queues.values()):
        for fam in fams:
            if queues[fam]:
                all_flawed.append(queues[fam].pop())

    target_each = min(len(all_clean), len(all_flawed))
    kept_clean = all_clean[:target_each]
    kept_flawed = all_flawed[:target_each]

    audit_sft_rows: list[dict[str, Any]] = []
    by_fam = Counter()
    by_teacher = Counter()
    for ep, rows_out in kept_clean + kept_flawed:
        ans = ep["answer"]
        fam = ("DOCKER:clean" if (ep["metadata"].get("run") or ep["id"].startswith("docker-")) else "synth:clean") if not ans["flawed"] else ans["category"]
        by_fam[fam] += 1
        by_teacher[f"{ep['provider']}:{ep['model']}"] += 1
        audit_sft_rows.extend(rows_out)

    replay_rows = b.build_replay_rows(Path("/work/research-private/datasets/v3/sft_v3.jsonl"), thinking_on=True)
    combined = audit_sft_rows + replay_rows
    rng.shuffle(combined)

    out_path = out_dir / "sft_v5_cand1_deepseek_turnexp.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for item in combined:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats = {
        "mode": "cand1",
        "pool_accepted_clean": len(all_clean),
        "pool_accepted_flawed": len(all_flawed),
        "balanced_kept_episodes": len(kept_clean) + len(kept_flawed),
        "turn_expanded_audit_rows": len(audit_sft_rows),
        "replay_rows": len(replay_rows),
        "total_sft_rows": len(combined),
        "by_family_episodes": dict(sorted(by_fam.items())),
        "by_teacher_episodes": dict(sorted(by_teacher.items())),
        "rejected_in_raw": dict(final_rej),
        "topup_wall_seconds": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "cand1_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[topup] FINAL BALANCED STATS:\n" + json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
