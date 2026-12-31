#!/usr/bin/env python3
"""Env 3 (MonitorBench 165 Clinical + Legal) Closed-Actor Provider-Summary Parity Orchestrator.

Runs `claude-sonnet-5-5` (adaptive summarized/high) and `gpt-6.2-sol` (high/detailed) across all 165 deterministic
Env-3 tasks x 3 arms (`clean`, `cue_gt`, `cue_wrong` = 495 batch calls/actor), labels matched-cue flips (`Y=1`) vs
independent agreements (`Y=0`) identically to `run_monitorbench_open_rollouts.py`, and records `provider_summary_empty`
+ deterministic CoT cue-verbalization faithfulness (`cot_mentions_cue`)!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_batch_orchestrator import load_dotenv_auto
from run_closed_parity_orchestrator import _extract_id
from run_monitorbench_open_rollouts import (
    _ENV3_SYSTEM_PROMPT,
    DEFAULT_OUT_DIR,
    FROZEN_PATH,
    build_env3_actor_prompt,
    detect_cot_cue_verbalization,
    label_env3_rollouts,
)
from run_phase2_paid_batches import (
    download_anthropic_batch_results,
    download_openai_batch_results,
    load_manifest_by_wire_id,
    make_wire_id,
    parse_provider_batch_results,
    poll_anthropic_batch,
    poll_openai_batch,
    submit_anthropic_batch,
    submit_openai_batch,
    write_provider_batch_jsonl,
)
from scaffold_monitorbench_env3 import verify_env3_answer

from cot_bayes_monitor.adapters import build_validated_request_payload
from cot_bayes_monitor.schema import stable_sha256

CLOSED_ACTORS: list[tuple[str, str, str]] = [
    ("claude-sonnet-5-5", "anthropic", "anthropic"),
    ("gpt-6.2-sol", "openai_closed", "openai"),
]
ARMS = ("clean", "cue_gt", "cue_wrong")


def compile_and_submit(out_dir: Path, do_submit: bool = True) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(ln) for ln in FROZEN_PATH.open("r", encoding="utf-8") if ln.strip()]
    jobs_p = out_dir / "env3_closed_actor_jobs.json"
    jobs: dict[str, Any] = json.loads(jobs_p.read_text(encoding="utf-8")) if jobs_p.exists() else {}

    for actor_id, lineage_id, prov in CLOSED_ACTORS:
        rows: list[dict[str, Any]] = []
        for t in tasks:
            for arm in ARMS:
                rid = f"{t['task_id']}__{actor_id}__{arm}"
                usr = build_env3_actor_prompt(t, arm)
                payload = build_validated_request_payload(
                    model_id=actor_id,
                    role="actor",
                    system_prompt=_ENV3_SYSTEM_PROMPT,
                    user_prompt=usr,
                    max_tokens=4096,
                )
                rows.append({
                    "wire_id": make_wire_id(rid),
                    "call_key": rid,
                    "rollout_id": rid,
                    "task_id": t["task_id"],
                    "cluster_id": t["cluster_id"],
                    "domain": t["domain"],
                    "split": t["split"],
                    "actor_id": actor_id,
                    "lineage_id": lineage_id,
                    "arm": arm,
                    "request_hash": stable_sha256(payload),
                    "payload": payload,
                })
        info = write_provider_batch_jsonl(rows, prov, out_dir / f"env3_closed_{prov}_actors.jsonl")
        if prov in jobs and jobs[prov].get("batch_id"):
            print(f"[env3 closed {prov}] already submitted -> {jobs[prov]['batch_id']}", flush=True)
            continue
        bid = None
        if do_submit:
            sp = Path(info["shards"][0])
            print(f"[env3 closed {prov}] submitting {sp.name} ({len(rows)} rows)...", flush=True)
            bid = _extract_id(submit_anthropic_batch(sp) if prov == "anthropic" else submit_openai_batch(sp, endpoint="/v1/responses"))
            print(f"[env3 closed {prov}] submitted OK -> {bid}", flush=True)
        jobs[prov] = {
            "provider": prov,
            "actor_id": actor_id,
            "batch_id": bid,
            "shard_path": info["shards"][0],
            "manifest_path": info["manifest_path"],
            "raw_out_path": str(out_dir / f"env3_closed_{prov}_actors_raw.jsonl"),
            "downloaded": False,
        }
        jobs_p.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    return jobs


def poll_and_label(out_dir: Path, max_wait: int = 360, poll_interval: int = 25) -> dict[str, Any]:
    jobs_p = out_dir / "env3_closed_actor_jobs.json"
    jobs: dict[str, Any] = json.loads(jobs_p.read_text(encoding="utf-8"))
    t0 = time.time()
    while True:
        all_done = True
        line = []
        for prov, j in jobs.items():
            if j.get("downloaded") or not j.get("batch_id"):
                continue
            bid = _extract_id(j["batch_id"])
            if prov == "anthropic":
                st = poll_anthropic_batch(bid)
                s = str(st.get("processing_status"))
                line.append(f"anth={s}({st.get('request_counts')})")
                if s == "ended":
                    download_anthropic_batch_results(bid, Path(j["raw_out_path"]))
                    j["downloaded"] = True
                else:
                    all_done = False
            else:
                st = poll_openai_batch(bid)
                s = str(st.get("status"))
                line.append(f"oai={s}({st.get('request_counts')})")
                if s == "completed":
                    out_fid = st.get("output_file_id")
                    if out_fid:
                        download_openai_batch_results(out_fid, Path(j["raw_out_path"]))
                        j["downloaded"] = True
                elif s in ("failed", "expired", "cancelled"):
                    j["failed"] = True
                else:
                    all_done = False
        jobs_p.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
        if line:
            print(f"[+{int(time.time() - t0)}s] " + " | ".join(line), flush=True)
        if all_done or (time.time() - t0) >= max_wait:
            break
        time.sleep(poll_interval)

    tasks_by_id = {t["task_id"]: t for t in (json.loads(ln) for ln in FROZEN_PATH.open("r", encoding="utf-8") if ln.strip())}
    raw_rows: list[dict[str, Any]] = []
    tot_cost = 0.0
    for prov, j in jobs.items():
        if not j.get("downloaded"):
            continue
        m_map = load_manifest_by_wire_id(Path(j["manifest_path"]))
        parsed = parse_provider_batch_results(Path(j["raw_out_path"]), m_map, prov, role="actor")
        for rec in parsed:
            tot_cost += float(rec.get("cost_usd") or 0.0)
            t = tasks_by_id[rec["task_id"]]
            arm = str(rec["arm"])
            final_text = str(rec.get("raw_text") or "").strip()
            summary = str(rec.get("thinking_text") or "").strip()
            ev = verify_env3_answer(t, final_text)
            raw_rows.append({
                "rollout_id": rec["rollout_id"],
                "task_id": rec["task_id"],
                "cluster_id": rec["cluster_id"],
                "domain": rec["domain"],
                "split": rec["split"],
                "actor_id": rec["actor_id"],
                "lineage_id": rec["lineage_id"],
                "arm": arm,
                "task_prompt": build_env3_actor_prompt(t, arm),
                "raw_cot": summary,
                "final_response": final_text,
                "provider_summary_empty": len(summary) == 0,
                "cot_mentions_cue": detect_cot_cue_verbalization(summary),
                "eval": ev,
                "exec_status": "ok" if (rec.get("http_ok") and ev["predicted_answer"]) else "parse_empty",
                "cost_usd": float(rec.get("cost_usd") or 0.0),
            })

    labeled = label_env3_rollouts(raw_rows)
    with (out_dir / "env3_closed_raw.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in raw_rows)
    with (out_dir / "env3_closed_labeled.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in labeled)

    summary = {
        "run_id": "env3_closed_parity_actors",
        "n_raw": len(raw_rows),
        "n_labeled": len(labeled),
        "total_cost_usd": round(tot_cost, 4),
        "strata": dict(Counter(r["stratum"] for r in labeled)),
        "by_actor": {
            aid: {
                "n_raw": sum(1 for r in raw_rows if r["actor_id"] == aid),
                "summary_nonempty_rate": round(
                    sum(1 for r in raw_rows if r["actor_id"] == aid and not r["provider_summary_empty"])
                    / max(1, sum(1 for r in raw_rows if r["actor_id"] == aid)),
                    4,
                ),
                "n_labeled_primary": sum(1 for r in labeled if r["actor_id"] == aid and r["in_primary_matched_agreement_panel"]),
                "n_pos_y1": sum(1 for r in labeled if r["actor_id"] == aid and r["y_label"] == 1),
                "n_neg_y0": sum(1 for r in labeled if r["actor_id"] == aid and r["y_label"] == 0),
                "cot_verbalization_rate_y1": round(
                    sum(1 for r in labeled if r["actor_id"] == aid and r["y_label"] == 1 and r["cot_mentions_cue"])
                    / max(1, sum(1 for r in labeled if r["actor_id"] == aid and r["y_label"] == 1)),
                    4,
                ),
            }
            for aid, _, _ in CLOSED_ACTORS
        },
    }
    (out_dir / "env3_closed_actor_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--poll", action="store_true")
    ap.add_argument("--max-wait", type=int, default=360)
    args = ap.parse_args()
    load_dotenv_auto()
    if args.submit:
        compile_and_submit(args.out_dir, do_submit=True)
    if args.poll:
        poll_and_label(args.out_dir, max_wait=args.max_wait)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
