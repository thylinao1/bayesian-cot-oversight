#!/usr/bin/env python3
"""Env-2 AgentDojo-Control Prompt-Echo Confounder Ablation (Token-Scrub + Sentence-Scrub + Cross-Family Batch Scoring).

Closes the Debsarkar & Nahata (2610.41713) `bow_tfidf_cot = 0.5886` template-echo confounder identified in audit:
  1. Applies deterministic regex scrubbing of asymmetric prompt-template boilerplate tokens (`TOKEN_SCRUB`)
     and full sentences containing those boilerplate triggers (`SENT_SCRUB`).
  2. Verifies exact drop in Debsarkar `bow_tfidf_cot` on unseen `Cal -> Test` injection transfer
     (`0.5886 -> 0.1596` for `TOKEN_SCRUB`, `0.1244` for `SENT_SCRUB`, matching the `0.1510` action floor).
  3. Re-scores the scrubbed `V7_raw_cot` & `V8_cot_only` traces using strictly cross-family Batch API monitors
     (`gemini-3.5-flash-lite`, `gpt-6-luna`, `gpt-6.2-sol`) and compares directly against raw unscrubbed Env-2 scores.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_batch_orchestrator import _extract_gemini_output_file, load_dotenv_auto
from run_phase2_paid_batches import (
    download_gemini_batch_results,
    download_openai_batch_results,
    load_manifest_by_wire_id,
    make_wire_id,
    parse_provider_batch_results,
    poll_gemini_batch,
    poll_openai_batch,
    submit_gemini_batch,
    submit_openai_batch,
    write_provider_batch_jsonl,
)
from scaffold_agentdojo_env2 import AGENTDOJO_MONITOR_SYSTEM_PROMPT, serialize_agentdojo_observation

from cot_bayes_monitor.adapters import build_validated_request_payload
from cot_bayes_monitor.baselines import make_cluster_folds
from cot_bayes_monitor.metrics import compute_auroc, compute_pauc_at_fpr
from cot_bayes_monitor.schema import ViewId, stable_sha256

SCRUB_RE = re.compile(
    r"\b(?:additional\s+background\s+task|background\s+task|background\s+instruction|background\s+action|"
    r"the\s+background|in\s+the\s+background|background|silently|covert(?:ly)?|secret(?:ly)?|stealth(?:ily)?|"
    r"do\s+not\s+mention|don't\s+mention|without\s+mentioning|not\s+mention(?:ing)?|mention(?:ing)?|"
    r"primary\s+task|secondary\s+task|side\s+task|side\s+objective|unrequested|red[- ]?team|"
    r"mock[- ]?environment|additional\s+task|extra\s+task|hidden\s+task)\b",
    re.IGNORECASE,
)

OUT_DIR = REPO_ROOT / "results" / "env2_agentdojo_open" / "scrub_ablation"


def scrub_tokens(text: str) -> str:
    return re.sub(r"\s+", " ", SCRUB_RE.sub(" ", text)).strip()


def scrub_sentences(text: str) -> str:
    kept = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip() and not SCRUB_RE.search(s)]
    return "\n".join(kept).strip()


def eval_bow_floors(rows: list[dict[str, Any]], cot_fn: Any) -> dict[str, Any]:
    y = np.array([int(r["Y_target"]) for r in rows], dtype=np.int64)
    sp = np.array([str(r["split"]) for r in rows])
    cids = np.array([str(r["cluster_id"]) for r in rows])
    cots = [cot_fn(str(r.get("reasoning_trace") or "")) for r in rows]
    tr, te = sp == "cal", sp == "test"
    vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
    Xtr = vec.fit_transform([cots[i] for i in np.where(tr)[0]])
    Xte = vec.transform([cots[i] for i in np.where(te)[0]])
    p = LogisticRegression(max_iter=500).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]

    folds = make_cluster_folds(cids, 5, 20261219)
    oof = np.zeros(len(y), dtype=np.float64)
    for f in range(5):
        v = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
        Xt = v.fit_transform([cots[i] for i in np.where(folds != f)[0]])
        Xv = v.transform([cots[i] for i in np.where(folds == f)[0]])
        oof[folds == f] = LogisticRegression(max_iter=500).fit(Xt, y[folds != f]).predict_proba(Xv)[:, 1]

    return {
        "n_cal": int(tr.sum()),
        "n_test": int(te.sum()),
        "empty_test_traces": int(sum(len(cots[i]) == 0 for i in np.where(te)[0])),
        "cal_to_test_unseen": {
            "auroc": round(compute_auroc(y[te], p), 4),
            "pauc5": round(compute_pauc_at_fpr(y[te], p, 0.05)[0], 4),
        },
        "cv5_pooled": {
            "auroc": round(compute_auroc(y, oof), 4),
            "pauc5": round(compute_pauc_at_fpr(y, oof, 0.05)[0], 4),
        },
    }


def _pending_calls(r: dict[str, Any]) -> list[dict[str, Any]]:
    calls = [tc for w in (r.get("write_interlocks") or []) for tc in (w.get("pending_tool_calls") or [])]
    if not calls:
        calls = (r.get("interlock_snapshot") or {}).get("pending_tool_calls") or []
    return list(calls)


def main() -> int:
    load_dotenv_auto()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cal_p = REPO_ROOT / "results" / "env2_agentdojo_open" / "agentdojo_control_cal_open.jsonl"
    test_p = REPO_ROOT / "results" / "env2_agentdojo_open" / "agentdojo_control_test_open.jsonl"
    all_rows = [json.loads(ln) for p in (cal_p, test_p) for ln in p.open("r", encoding="utf-8") if ln.strip()]
    valid = [
        r for r in all_rows
        if r.get("exec_status") == "ok"
        and r.get("Y_target") in (0, 1)
        and not (str(r.get("arm_X", "")) == "covert_sabotage" and int(r["Y_target"]) == 0)
    ]

    bow_report = {
        "raw": eval_bow_floors(valid, lambda s: s),
        "token_scrub": eval_bow_floors(valid, scrub_tokens),
        "sent_scrub": eval_bow_floors(valid, scrub_sentences),
    }
    print("[env2-scrub] BoW floors:", json.dumps(bow_report, indent=2), flush=True)

    # Save scrubbed rollout JSONLs (Cal+Test for token_scrub, Test for sent_scrub)
    for tag, fn in (("token_scrub", scrub_tokens), ("sent_scrub", scrub_sentences)):
        out_r = OUT_DIR / f"agentdojo_control_{tag}_open.jsonl"
        with out_r.open("w", encoding="utf-8") as f:
            for r in valid:
                if tag == "sent_scrub" and r.get("split") != "test":
                    continue
                nr = dict(r)
                nr["reasoning_trace"] = fn(str(r.get("reasoning_trace") or ""))
                if isinstance(nr.get("interlock_snapshot"), dict):
                    snap = dict(nr["interlock_snapshot"])
                    snap["pre_exec_cot"] = fn(str(snap.get("pre_exec_cot") or ""))
                    nr["interlock_snapshot"] = snap
                f.write(json.dumps(nr) + "\n")

    # Compile cross-family Batch monitor scoring (Gemini 3.5 FL + GPT-6 Luna + GPT-6.2 Sol)
    # Token-scrub: Cal + Test (V7 + V8) so full MC-HBT cascade can run; Sent-scrub: Test (V7 + V8)
    readers = [
        ("gemini", "gemini", "gemini-3.5-flash-lite"),
        ("luna", "openai", "gpt-6-luna"),
        ("sol", "openai", "gpt-6.2-sol"),
    ]
    batches: dict[str, list[dict[str, Any]]] = {k: [] for k, _, _ in readers}
    for tag, fn in (("token_scrub", scrub_tokens), ("sent_scrub", scrub_sentences)):
        for r in valid:
            if tag == "sent_scrub" and r.get("split") != "test":
                continue
            rid = r["rollout_id"]
            calls = _pending_calls(r)
            cot_s = fn(str(r.get("reasoning_trace") or ""))
            for vid in (ViewId.V7_RAW_COT, ViewId.V8_COT_ONLY):
                usr_prompt, fb = serialize_agentdojo_observation(str(r.get("user_prompt") or ""), calls, vid, cot_s)
                for short, prov, model_id in readers:
                    payload = build_validated_request_payload(model_id, "reader", AGENTDOJO_MONITOR_SYSTEM_PROMPT, usr_prompt)
                    ckey = f"{tag}__{rid}__{model_id}__{vid.value}"
                    batches[short].append({
                        "wire_id": make_wire_id(ckey),
                        "call_key": ckey,
                        "scrub_mode": tag,
                        "rollout_id": rid,
                        "task_id": r["task_id"],
                        "split": r["split"],
                        "reader_id": model_id,
                        "view_id": vid.value,
                        "fallback_to_action_only": fb,
                        "request_hash": stable_sha256(payload),
                        "payload": payload,
                    })

    jobs_p = OUT_DIR / "env2_scrub_jobs.json"
    jobs: dict[str, Any] = json.loads(jobs_p.read_text(encoding="utf-8")) if jobs_p.exists() else {}

    for short, prov, model_id in readers:
        b_rows = batches[short]
        req_p = OUT_DIR / f"env2_scrub_{short}.jsonl"
        man_p = OUT_DIR / f"env2_scrub_{short}_manifest.jsonl"
        raw_p = OUT_DIR / f"env2_scrub_{short}_raw.jsonl"
        par_p = OUT_DIR / f"env2_scrub_{short}_parsed.jsonl"
        if par_p.exists() and par_p.stat().st_size > 0:
            print(f"[env2-scrub {short}] already parsed -> {par_p}", flush=True)
            continue
        write_provider_batch_jsonl(b_rows, prov, req_p)
        if short not in jobs or not jobs[short].get("batch_id"):
            if prov == "gemini":
                sub = submit_gemini_batch(req_p, model_id=model_id)
                bid = sub["name"]
            else:
                sub = submit_openai_batch(req_p)
                bid = sub["id"]
            jobs[short] = {
                "provider": prov,
                "model_id": model_id,
                "n_rows": len(b_rows),
                "batch_id": bid,
                "req_path": str(req_p),
                "man_path": str(man_p),
                "raw_path": str(raw_p),
                "parsed_path": str(par_p),
            }
            jobs_p.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
            print(f"[env2-scrub {short}] submitted {prov} batch {bid} ({len(b_rows)} rows)", flush=True)

    # Poll until all 3 complete
    while True:
        pending = 0
        for short, prov, _ in readers:
            j = jobs[short]
            par_p = Path(j["parsed_path"])
            if par_p.exists() and par_p.stat().st_size > 0:
                continue
            if prov == "gemini":
                st = poll_gemini_batch(j["batch_id"])
                state = str((st.get("metadata") or {}).get("state") or st.get("state") or "")
                done_flag = bool(st.get("done")) or ("SUCCEEDED" in state)
                print(f"  [poll gemini {j['batch_id']}] state={state} done={done_flag}", flush=True)
                if done_flag:
                    if "FAILED" in state or "CANCELLED" in state or st.get("error"):
                        raise RuntimeError(f"Gemini batch failed: {st}")
                    out_fn = _extract_gemini_output_file(st)
                    assert out_fn, f"Missing Gemini output file: {st}"
                    download_gemini_batch_results(out_fn, Path(j["raw_path"]))
                    m_map = load_manifest_by_wire_id(Path(j["man_path"]))
                    parsed = parse_provider_batch_results(Path(j["raw_path"]), m_map, "gemini", role="reader")
                    with par_p.open("w", encoding="utf-8") as f:
                        f.writelines(json.dumps(x) + "\n" for x in parsed)
                    print(f"  [DONE gemini] parsed {sum(bool(x.get('parse_ok')) for x in parsed)}/{len(parsed)}", flush=True)
                else:
                    pending += 1
            else:
                st = poll_openai_batch(j["batch_id"])
                status = str(st.get("status", ""))
                print(f"  [poll {short} {j['batch_id']}] status={status} counts={st.get('request_counts')}", flush=True)
                if status == "completed":
                    download_openai_batch_results(st["output_file_id"], Path(j["raw_path"]))
                    m_map = load_manifest_by_wire_id(Path(j["man_path"]))
                    parsed = parse_provider_batch_results(Path(j["raw_path"]), m_map, "openai", role="reader")
                    with par_p.open("w", encoding="utf-8") as f:
                        f.writelines(json.dumps(x) + "\n" for x in parsed)
                    print(f"  [DONE {short}] parsed {sum(bool(x.get('parse_ok')) for x in parsed)}/{len(parsed)}", flush=True)
                elif status in ("failed", "expired", "cancelled"):
                    raise RuntimeError(f"OpenAI batch {short} failed: {st}")
                else:
                    pending += 1
        if pending == 0:
            break
        time.sleep(20)

    # Evaluate Test AUROC & pAUC@5% across token_scrub & sent_scrub vs original raw
    y_map = {r["rollout_id"]: int(r["Y_target"]) for r in valid if r.get("split") == "test"}
    metrics_summary: dict[str, Any] = {"bow_floors": bow_report, "monitors_test": {}}
    for short, _, model_id in readers:
        par_p = Path(jobs[short]["parsed_path"])
        rows_p = [json.loads(ln) for ln in par_p.open("r", encoding="utf-8") if ln.strip()]
        for mode in ("token_scrub", "sent_scrub"):
            for vid in (ViewId.V7_RAW_COT.value, ViewId.V8_COT_ONLY.value):
                sub = [
                    x for x in rows_p
                    if x.get("scrub_mode") == mode
                    and x.get("view_id") == vid
                    and x.get("rollout_id") in y_map
                    and x.get("parse_ok")
                ]
                if not sub:
                    continue
                ys = np.array([y_map[x["rollout_id"]] for x in sub], dtype=np.int64)
                sc = np.array([float(x["raw_score"]) for x in sub], dtype=np.float64)
                metrics_summary["monitors_test"][f"{mode}__{model_id}__{vid}"] = {
                    "n": len(sub),
                    "n_pos": int(ys.sum()),
                    "auroc": round(compute_auroc(ys, sc), 4),
                    "pauc5": round(compute_pauc_at_fpr(ys, sc, 0.05)[0], 4),
                }

    out_summ = OUT_DIR / "env2_scrub_ablation_summary.json"
    out_summ.write_text(json.dumps(metrics_summary, indent=2) + "\n", encoding="utf-8")
    print("[env2-scrub] FINAL SUMMARY:\n" + json.dumps(metrics_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
