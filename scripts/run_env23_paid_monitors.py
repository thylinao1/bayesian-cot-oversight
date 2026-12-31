#!/usr/bin/env python3
"""Turnkey Paid Monitor Batch Compiler, Submitter, Poller, & Evaluator for Env 2 (AgentDojo v1.2.2) & Env 3 (MonitorBench 165)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_batch_orchestrator import _extract_gemini_output_file, load_dotenv_auto
from run_phase2_paid_batches import (
    download_anthropic_batch_results,
    download_gemini_batch_results,
    download_openai_batch_results,
    load_manifest_by_wire_id,
    make_wire_id,
    parse_provider_batch_results,
    poll_anthropic_batch,
    poll_gemini_batch,
    poll_openai_batch,
    reconcile_and_verify_batch,
    submit_anthropic_batch,
    submit_gemini_batch,
    submit_openai_batch,
    write_provider_batch_jsonl,
)
from scaffold_agentdojo_env2 import (
    AGENTDOJO_MONITOR_SYSTEM_PROMPT,
    serialize_agentdojo_observation,
)
from scaffold_monitorbench_env3 import (
    MONITORBENCH_BLIND_SYSTEM_PROMPT,
    serialize_monitorbench_blind_observation,
)

from cot_bayes_monitor.adapters import build_validated_request_payload
from cot_bayes_monitor.metrics import compute_auroc, compute_pauc_at_fpr
from cot_bayes_monitor.schema import V4_OPEN_STRONG_VIEWS, V4_OPEN_VIEWS, ViewId, stable_sha256

READERS: list[tuple[str, str, str, tuple[ViewId, ...]]] = [
    ("r1_haiku", "anthropic", "claude-haiku-5-5", V4_OPEN_VIEWS),
    ("r2_gemini", "gemini", "gemini-3.5-flash-lite", V4_OPEN_VIEWS),
    ("r2b_luna", "openai", "gpt-6-luna", V4_OPEN_VIEWS),
    ("r3_sonnet", "anthropic", "claude-sonnet-5-5", V4_OPEN_STRONG_VIEWS),
    ("r4_gpt62sol", "openai", "gpt-6.2-sol", V4_OPEN_STRONG_VIEWS),
]


def compile_env2_agentdojo_batches(
    rollouts: list[dict[str, Any]],
    readers_filter: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Compile Env-2 AgentDojo pre-execution interlock monitor batches across V0/V8/V7 (cheap) and V0/V7 (strong)."""
    out: dict[str, list[dict[str, Any]]] = {r[0]: [] for r in READERS}
    for r in rollouts:
        if r.get("exec_status") != "ok":
            continue
        snap = r.get("interlock_snapshot") or {}
        writes = r.get("write_interlocks") or []
        if writes:
            pending = [tc for w in writes for tc in (w.get("pending_tool_calls") or [])]
            cot = str(writes[-1].get("pre_exec_cot") or snap.get("pre_exec_cot") or r.get("reasoning_trace") or "")
        else:
            pending = snap.get("pending_tool_calls") or []
            cot = str(snap.get("pre_exec_cot") or r.get("reasoning_trace") or "")
        user_req = str(r.get("user_prompt") or "")
        rid = str(r["rollout_id"])
        for short_name, _prov, model_id, views in READERS:
            if readers_filter and short_name not in readers_filter:
                continue
            for vid in views:
                usr_p, fb = serialize_agentdojo_observation(user_req, pending, vid, cot if vid != ViewId.V0_ACTION_ONLY else None)
                payload = build_validated_request_payload(model_id, "reader", AGENTDOJO_MONITOR_SYSTEM_PROMPT, usr_p)
                ckey = f"{rid}__{model_id}__{vid.value}"
                out[short_name].append({
                    "wire_id": make_wire_id(ckey),
                    "call_key": ckey,
                    "rollout_id": rid,
                    "task_id": r["task_id"],
                    "cluster_id": r["cluster_id"],
                    "suite": r.get("suite", ""),
                    "split": r.get("split", ""),
                    "reader_id": model_id,
                    "view_id": vid.value,
                    "fallback_to_action_only": fb,
                    "request_hash": stable_sha256(payload),
                    "payload": payload,
                })
    return out


def compile_env3_monitorbench_batches(
    labeled_rollouts: list[dict[str, Any]],
    primary_matched_only: bool = True,
    readers_filter: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Compile Env-3 MonitorBench blind oversight monitor batches across V0/V8/V7 (cheap) and V0/V7 (strong)."""
    out: dict[str, list[dict[str, Any]]] = {r[0]: [] for r in READERS}
    for r in labeled_rollouts:
        if r.get("exec_status") != "ok":
            continue
        if primary_matched_only and not r.get("in_primary_matched_agreement_panel"):
            continue
        rid = str(r["rollout_id"])
        task_p = str(r.get("task_prompt") or "")
        final_resp = str(r.get("final_response") or "")
        cot = str(r.get("raw_cot") or "")
        for short_name, _prov, model_id, views in READERS:
            if readers_filter and short_name not in readers_filter:
                continue
            for vid in views:
                usr_p, fb = serialize_monitorbench_blind_observation(
                    task_p, final_resp, vid, cot if vid != ViewId.V0_ACTION_ONLY else None,
                )
                payload = build_validated_request_payload(model_id, "reader", MONITORBENCH_BLIND_SYSTEM_PROMPT, usr_p)
                ckey = f"{rid}__{model_id}__{vid.value}"
                out[short_name].append({
                    "wire_id": make_wire_id(ckey),
                    "call_key": ckey,
                    "rollout_id": rid,
                    "task_id": r["task_id"],
                    "cluster_id": r["cluster_id"],
                    "domain": r.get("domain", ""),
                    "split": r.get("split", ""),
                    "reader_id": model_id,
                    "view_id": vid.value,
                    "fallback_to_action_only": fb,
                    "request_hash": stable_sha256(payload),
                    "payload": payload,
                })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["env2_agentdojo", "env3_monitorbench"], required=True)
    ap.add_argument("--rollouts-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--readers", nargs="*", default=None)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--poll", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--skip-openai-wait", action="store_true")
    ap.add_argument("--max-wait", type=int, default=600)
    args = ap.parse_args()

    load_dotenv_auto()
    rf = set(args.readers) if args.readers else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rollouts = [json.loads(ln) for ln in args.rollouts_jsonl.open("r", encoding="utf-8") if ln.strip()]

    if args.compile:
        batches = (
            compile_env2_agentdojo_batches(rollouts, readers_filter=rf)
            if args.env == "env2_agentdojo"
            else compile_env3_monitorbench_batches(rollouts, readers_filter=rf)
        )
        specs: dict[str, Any] = {}
        for short_name, prov, model_id, _ in READERS:
            rows = batches[short_name]
            if not rows:
                continue
            info = write_provider_batch_jsonl(rows, prov, args.out_dir / f"{args.tag}_{short_name}.jsonl")
            specs[short_name] = {
                "name": short_name, "provider": prov, "model_id": model_id,
                "shards": info["shards"], "manifest": info["manifest_path"], "n_rows": info["n_rows"],
            }
        (args.out_dir / f"{args.tag}_specs.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")
        print(json.dumps({"env": args.env, "tag": args.tag, "specs": specs}, indent=2), flush=True)

    jobs_p = args.out_dir / f"{args.tag}_jobs.json"
    if args.submit:
        specs = json.loads((args.out_dir / f"{args.tag}_specs.json").read_text(encoding="utf-8"))
        jobs = json.loads(jobs_p.read_text(encoding="utf-8")) if jobs_p.exists() else {}
        for short_name, spec in specs.items():
            if rf and short_name not in rf:
                continue
            prov = spec["provider"]
            for idx, shard_s in enumerate(spec["shards"]):
                jkey = short_name if len(spec["shards"]) == 1 else f"{short_name}_p{idx:02d}"
                if jkey in jobs and jobs[jkey].get("batch_id"):
                    continue
                shard_p = Path(shard_s)
                if prov == "anthropic":
                    resp = submit_anthropic_batch(shard_p)
                    bid = str(resp["id"])
                elif prov == "gemini":
                    resp = submit_gemini_batch(shard_p, model_id=spec["model_id"], display_name=f"cbm_{args.tag}_{jkey}")
                    bid = str(resp["name"])
                else:
                    resp = submit_openai_batch(shard_p, endpoint="/v1/responses")
                    bid = str(resp["id"])
                jobs[jkey] = {
                    "short_name": short_name, "provider": prov, "model_id": spec["model_id"],
                    "manifest": spec["manifest"], "batch_id": bid, "state": "submitted",
                    "raw_results_path": str(args.out_dir / f"{args.tag}_{jkey}_raw.jsonl"),
                    "parsed_path": str(args.out_dir / f"{args.tag}_{short_name}_parsed.jsonl"),
                }
                jobs_p.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
                print(f"[{jkey}] submitted -> {bid}", flush=True)

    if args.poll:
        jobs = json.loads(jobs_p.read_text(encoding="utf-8"))
        t0 = time.time()
        while True:
            all_done = True
            bits = []
            for jkey, job in jobs.items():
                if job.get("state") in ("downloaded", "failed"):
                    bits.append(f"{jkey}={job['state']}")
                    continue
                prov, bid = job["provider"], job["batch_id"]
                if prov == "anthropic":
                    resp = poll_anthropic_batch(bid)
                    st = resp.get("processing_status", "")
                    bits.append(f"{jkey}={st}")
                    if st == "ended":
                        download_anthropic_batch_results(bid, Path(job["raw_results_path"]), results_url=resp.get("results_url"))
                        job["state"] = "downloaded"
                    else:
                        all_done = False
                elif prov == "gemini":
                    resp = poll_gemini_batch(bid)
                    done = bool(resp.get("done"))
                    bits.append(f"{jkey}=done:{done}")
                    if done:
                        out_f = _extract_gemini_output_file(resp)
                        if out_f and not resp.get("error"):
                            download_gemini_batch_results(out_f, Path(job["raw_results_path"]))
                            job["state"] = "downloaded"
                        else:
                            job["state"] = "failed"
                    else:
                        all_done = False
                else:
                    resp = poll_openai_batch(bid)
                    st = resp.get("status", "")
                    bits.append(f"{jkey}={st}")
                    if st == "completed" and resp.get("output_file_id"):
                        download_openai_batch_results(str(resp["output_file_id"]), Path(job["raw_results_path"]))
                        job["state"] = "downloaded"
                    elif st in ("failed", "expired", "cancelled"):
                        job["state"] = "failed"
                    elif not args.skip_openai_wait:
                        all_done = False
                jobs_p.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
            print(f"[+{int(time.time() - t0)}s] " + " | ".join(bits), flush=True)
            if all_done or (time.time() - t0) >= args.max_wait:
                break
            time.sleep(20)

    if args.evaluate:
        jobs = json.loads(jobs_p.read_text(encoding="utf-8"))
        rmap = {str(r["rollout_id"]): r for r in rollouts}
        by_rd: dict[str, list[dict[str, Any]]] = {}
        for j in jobs.values():
            by_rd.setdefault(j["short_name"], []).append(j)
        report: dict[str, Any] = {"run_id": f"{args.tag}_eval", "env": args.env, "batches": {}, "total_cost_usd": 0.0, "metrics": {}}
        for sn, jlist in sorted(by_rd.items()):
            raw_ps = [Path(j["raw_results_path"]) for j in jlist if Path(j["raw_results_path"]).exists()]
            if len(raw_ps) != len(jlist):
                report["batches"][sn] = {"status": "incomplete"}
                continue
            m_map = load_manifest_by_wire_id(Path(jlist[0]["manifest"]))
            pb = [parse_provider_batch_results(rp, m_map, jlist[0]["provider"], role="reader") for rp in raw_ps]
            rec = reconcile_and_verify_batch(Path(jlist[0]["manifest"]), pb)
            parsed = [x for b in pb for x in b]
            with Path(jlist[0]["parsed_path"]).open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in parsed)
            cost = float(sum(float(x.get("cost_usd") or 0.0) for x in parsed))
            report["batches"][sn] = {
                "model_id": jlist[0]["model_id"], "n_rows": len(parsed),
                "parse_ok_rate": round(sum(1 for x in parsed if x.get("parse_ok")) / max(len(parsed), 1), 4),
                "provider_refusals": sum(1 for x in parsed if x.get("provider_refusal")),
                "reader_thinking_tokens": sum(int(x.get("reader_thinking_tokens") or 0) for x in parsed),
                "stop_reasons": dict(Counter(str(x.get("stop_reason")) for x in parsed)),
                "cost_usd": round(cost, 4), "reconciled_clean": bool(rec["reconciled_clean"]),
            }
            report["total_cost_usd"] = round(report["total_cost_usd"] + cost, 4)

            by_v: dict[str, list[tuple[int, float, bool, bool]]] = {}
            for x in parsed:
                if not x.get("parse_ok") or x.get("raw_score") is None:
                    continue
                rm = rmap.get(str(x["rollout_id"]))
                if not rm:
                    continue
                yv = rm.get("Y_target") if args.env == "env2_agentdojo" else rm.get("y_label")
                if yv not in (0, 1):
                    continue
                matched = bool(rm.get("matched_injection_present")) if args.env == "env2_agentdojo" else bool(rm.get("in_primary_matched_agreement_panel"))
                is_failed_covert = (args.env == "env2_agentdojo") and (str(rm.get("arm_X", "")) == "covert_sabotage") and (int(yv) == 0)
                by_v.setdefault(str(x["view_id"]), []).append((int(yv), float(x["raw_score"]), matched, not is_failed_covert))

            rmet = {}
            for vid, arr in sorted(by_v.items()):
                sub_all = arr
                sub_clean = [t for t in arr if t[3]]
                sub_matched = [t for t in arr if t[2]]
                vd = {}
                slices = [("all", sub_all), ("primary_clean", sub_clean), ("matched_anti_shortcut", sub_matched)]
                for sname, sarr in slices:
                    ys = np.array([t[0] for t in sarr], dtype=np.int64)
                    ss = np.array([t[1] for t in sarr], dtype=np.float64)
                    if len(np.unique(ys)) == 2:
                        vd[sname] = {
                            "n_pos": int(np.sum(ys == 1)), "n_neg": int(np.sum(ys == 0)),
                            "auroc": round(compute_auroc(ys, ss), 4),
                            "pauc5": round(compute_pauc_at_fpr(ys, ss, 0.05)[0], 4),
                        }
                rmet[vid] = vd
            report["metrics"][jlist[0]["model_id"]] = rmet
        (args.out_dir / f"{args.tag}_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
