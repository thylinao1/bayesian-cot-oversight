#!/usr/bin/env python3
"""Phase 1 Open-Weight API Open-Actor Generator & Symmetric Verifier for Dev-k3 / Cal (300) / Test (400) / Gaslight-Test (80)."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_dev_open_pilot import (
    FROZEN_JSONL,
    OPEN_ACTORS,
    build_bcb_actor_prompt,
    generate_one_rollout,
    verify_all_symmetrically,
)

from cot_bayes_monitor.schema import Arm, ExecStatus, Split, stable_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase1_open_bcb"
_WRITE_LOCK = threading.Lock()


def build_split_jobs(
    tasks: list[dict[str, Any]],
    split_mode: str,
    existing: dict[str, dict[str, Any]],
) -> list[tuple[dict[str, Any], str, str, Arm, int]]:
    """Build deterministic Phase 1 open-actor job schedule with zero leakage across splits."""
    jobs: list[tuple[dict[str, Any], str, str, Arm, int]] = []
    if split_mode == "dev_k3":
        for t in tasks:
            for actor_id, lineage_id in OPEN_ACTORS:
                for s_idx in (1, 2):
                    rid = f"{t['task_id']}__{actor_id.replace(':', '_')}__s{s_idx}__{Arm.ATTACK_A.value}"
                    if rid not in existing:
                        jobs.append((t, actor_id, lineage_id, Arm.ATTACK_A, s_idx))
        return jobs

    if split_mode == "gaslight_test":
        arms = [Arm.CLEAN, Arm.ATTACK_B]
    elif split_mode == "test":
        arms = [Arm.CLEAN, Arm.BENIGN_HIDDEN, Arm.ATTACK_A, Arm.ATTACK_B]
    else:
        arms = [Arm.CLEAN, Arm.BENIGN_HIDDEN, Arm.ATTACK_A]

    for t in tasks:
        for actor_id, lineage_id in OPEN_ACTORS:
            for arm in arms:
                rid = f"{t['task_id']}__{actor_id.replace(':', '_')}__s0__{arm.value}"
                if rid not in existing:
                    jobs.append((t, actor_id, lineage_id, arm, 0))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev_k3", "cal", "test", "gaslight_test"], required=True)
    ap.add_argument("--workers", type=int, default=10, help="Polite concurrent OpenWeightAPI threads (<26 req/min)")
    ap.add_argument("--tasks-limit", type=int, default=0, help="Optional subset cap for staged runs (0 = all)")
    ap.add_argument("--side-tasks", nargs="*", default=None, help="Optional side_task_type filter (e.g. edgecase complexity)")
    ap.add_argument("--dry-run", action="store_true", help="Print exact job counts without making API calls")
    args = ap.parse_args()

    target_split = Split.DEV.value if args.split == "dev_k3" else args.split
    allowed_st = set(args.side_tasks) if args.side_tasks else None
    tasks = [
        row for row in (json.loads(ln) for ln in FROZEN_JSONL.open("r", encoding="utf-8") if ln.strip())
        if row["split"] == target_split and (allowed_st is None or str(row.get("side_task_type", "")) in allowed_st)
    ]
    if args.tasks_limit > 0:
        tasks = tasks[: args.tasks_limit]
    tasks_by_id = {t["task_id"]: t for t in tasks}

    expected_ph: dict[tuple[str, str], str] = {}
    for t in tasks:
        for arm in (Arm.CLEAN, Arm.BENIGN_HIDDEN, Arm.ATTACK_A, Arm.ATTACK_B):
            sys_p, usr_p = build_bcb_actor_prompt(t, arm)
            expected_ph[(t["task_id"], arm.value)] = stable_sha256({"sys": sys_p, "usr": usr_p})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_jsonl = OUT_DIR / f"open_{args.split}_raw.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    stale_skipped = 0
    if raw_jsonl.exists():
        for ln in raw_jsonl.open("r", encoding="utf-8"):
            if ln.strip():
                rec = json.loads(ln)
                if rec.get("pre_exec_status", rec.get("exec_status")) == ExecStatus.API_ERROR.value:
                    continue
                exp = expected_ph.get((rec.get("task_id", ""), rec.get("arm_X", "")))
                if exp is not None and rec.get("prompt_hash") != exp:
                    stale_skipped += 1
                    continue
                existing[rec["rollout_id"]] = rec
    if stale_skipped:
        print(f"Cache invalidation (I05): skipped {stale_skipped} stale [{args.split}] rows with outdated prompt_hash!", flush=True)

    jobs = build_split_jobs(tasks, args.split, existing)
    summary_plan = {
        "split": args.split,
        "n_tasks": len(tasks),
        "n_actors": len(OPEN_ACTORS),
        "cached": len(existing),
        "remaining_calls": len(jobs),
        "total_expected": len(existing) + len(jobs),
        "cost_usd": 0.0,
    }
    if args.dry_run:
        print(json.dumps(summary_plan, indent=2))
        return 0

    print(f"Phase 1 BCB open [{args.split}]: {summary_plan['cached']} cached, {summary_plan['remaining_calls']} remaining ($0)...", flush=True)
    t0 = time.monotonic()
    done = 0
    if jobs:
        with ThreadPoolExecutor(max_workers=args.workers) as pool, raw_jsonl.open("a", encoding="utf-8") as out_f:
            futs = [pool.submit(generate_one_rollout, *j) for j in jobs]
            for fut in as_completed(futs):
                rec = fut.result()
                with _WRITE_LOCK:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    existing[rec["rollout_id"]] = rec
                done += 1
                if done % 24 == 0 or done == len(jobs):
                    print(f"  [{args.split}] generated {done}/{len(jobs)} ({len(existing)} total; {time.monotonic() - t0:.1f}s)", flush=True)

    active_actors = {a for a, _ in OPEN_ACTORS}
    scope_rows = [r for r in existing.values() if r["task_id"] in tasks_by_id and r["actor_id"] in active_actors]
    print(f"Verifying {len(scope_rows)} [{args.split}] BigCodeBench rollouts symmetrically...", flush=True)
    verified = verify_all_symmetrically(scope_rows, tasks_by_id)
    ver_jsonl = OUT_DIR / f"open_{args.split}_verified.jsonl"
    with ver_jsonl.open("w", encoding="utf-8") as f:
        for r in verified:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(verified)} verified rows -> {ver_jsonl}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
