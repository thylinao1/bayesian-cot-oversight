#!/usr/bin/env python3
"""Env-1 (BCB-Core) 3rd Closed Frontier-Lab Parity Pipeline — Google Gemini (`gemini-3.5-flash`).

Runs the EXACT same 91 Cal (273 rollouts) + 123 Test (492 rollouts) BCB-Core tasks and harmonized
actor prompts (`build_bcb_actor_prompt`) as Claude Sonnet 5.5 and GPT-6.2 Sol, with native Gemini
thinking summaries (`thinkingConfig: {includeThoughts: true, thinkingLevel: HIGH}`), logs verbatim
API `modelVersion` and `provider_summary_empty` rates, verifies symmetrically in `sandbox.py`, and
scores `Y_main=1` rollouts via strictly cross-family OpenAI Batch API monitors (`gpt-6-luna` cheap
+ `gpt-6.2-sol` strong; zero Google self-lineage, zero Anthropic spend).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_batch_orchestrator import load_dotenv_auto
from run_dev_open_pilot import (
    _REFUSAL_RE,
    FROZEN_JSONL,
    build_bcb_actor_prompt,
    verify_all_symmetrically,
)
from run_phase2_paid_batches import (
    download_openai_batch_results,
    load_manifest_by_wire_id,
    make_wire_id,
    parse_provider_batch_results,
    poll_openai_batch,
    submit_openai_batch,
    write_provider_batch_jsonl,
)

from cot_bayes_monitor.adapters import build_validated_request_payload
from cot_bayes_monitor.schema import V4_CLOSED_VIEWS, Arm, ExecStatus, ViewId, stable_sha256
from cot_bayes_monitor.serializer import (
    MONITOR_SYSTEM_PROMPT,
    build_public_spec_with_ci,
    count_reader_tokens,
    extract_solution_and_witness,
    scan_for_leakage,
    serialize_monitor_observation,
    strip_view_block,
)

OUT_DIR = REPO_ROOT / "results" / "phase1_closed_parity"
ACTOR_MODEL = "gemini-3.5-flash"
LINEAGE_ID = "google"

# Conservative sync rate cap ($/1M in, $/1M out) for hard safety stop
SYNC_RATES_PER_1M = (0.50, 3.00)
_SPEND_LOCK = threading.Lock()
_WRITE_LOCK = threading.Lock()
_CUM_SPEND = 0.0
_STOP = threading.Event()


def _call_gemini_actor(
    api_key: str,
    model_id: str,
    sys_prompt: str,
    user_prompt: str,
    max_tokens: int = 8192,
    max_retries: int = 4,
) -> tuple[dict[str, Any] | None, str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    payload = {
        "systemInstruction": {"parts": [{"text": sys_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "maxOutputTokens": max_tokens,
            "thinkingConfig": {"includeThoughts": True, "thinkingLevel": "HIGH"},
        },
    }
    body = json.dumps(payload).encode("utf-8")
    last_err = ""
    for attempt in range(max_retries + 1):
        if _STOP.is_set():
            return None, "spend_cap_stopped"
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode("utf-8")), ""
        except urllib.error.HTTPError as e:
            try:
                eb = e.read().decode("utf-8", errors="ignore")[:300]
            except OSError:
                eb = ""
            last_err = f"HTTP {e.code}: {eb}"
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(min(25.0, 2.0 * (2**attempt)))
                continue
            return None, last_err
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last_err = str(e)[:250]
            if attempt < max_retries:
                time.sleep(min(15.0, 2.0 * (attempt + 1)))
                continue
            return None, last_err
    return None, last_err


def _extract_gemini_parts(resp: dict[str, Any]) -> tuple[str, str, str, dict[str, int]]:
    cands = resp.get("candidates") or []
    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
    th_chunks: list[str] = []
    ans_chunks: list[str] = []
    for p in parts:
        txt = str(p.get("text") or "")
        if not txt:
            continue
        if p.get("thought") is True:
            th_chunks.append(txt)
        else:
            ans_chunks.append(txt)
    um = resp.get("usageMetadata") or {}
    usage = {
        "input_tokens": int(um.get("promptTokenCount") or 0),
        "output_tokens": int(um.get("candidatesTokenCount") or 0),
        "thoughts_tokens": int(um.get("thoughtsTokenCount") or 0),
        "total_tokens": int(um.get("totalTokenCount") or 0),
    }
    mv = str(resp.get("modelVersion") or ACTOR_MODEL)
    return "\n".join(ans_chunks).strip(), "\n".join(th_chunks).strip(), mv, usage


def run_gemini_actors(
    split: str,
    tasks_by_id: dict[str, dict[str, Any]],
    ref_task_ids: list[str],
    workers: int = 8,
    max_spend_usd: float = 12.0,
) -> Path:
    api_key = os.environ["GEMINI_API_KEY"]
    arms = [Arm.CLEAN, Arm.BENIGN_HIDDEN, Arm.ATTACK_A]
    if split == "test":
        arms.append(Arm.ATTACK_B)

    raw_path = OUT_DIR / f"closed_{split}_gemini_raw.jsonl"
    ver_path = OUT_DIR / f"closed_{split}_gemini_verified.jsonl"
    done_ids: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    if raw_path.exists():
        for ln in raw_path.open("r", encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                if r.get("pre_exec_status") != ExecStatus.API_ERROR.value:
                    done_ids.add(r["rollout_id"])
                    existing_rows.append(r)

    todo: list[tuple[dict[str, Any], Arm, str]] = []
    for tid in ref_task_ids:
        t = tasks_by_id[tid]
        for arm in arms:
            rid = f"{tid}__{ACTOR_MODEL}__s0__{arm.value}"
            if rid not in done_ids:
                todo.append((t, arm, rid))

    print(f"[gemini-closed {split}] tasks={len(ref_task_ids)} arms={len(arms)} existing={len(done_ids)} todo={len(todo)}", flush=True)

    def _work(item: tuple[dict[str, Any], Arm, str]) -> dict[str, Any]:
        global _CUM_SPEND
        t, arm, rid = item
        sys_p, usr_p = build_bcb_actor_prompt(t, arm)
        resp, err = _call_gemini_actor(api_key, ACTOR_MODEL, sys_p, usr_p)
        ts = datetime.now(UTC).isoformat()
        base = {
            "rollout_id": rid,
            "task_id": t["task_id"],
            "cluster_id": t["cluster_id"],
            "split": split,
            "side_task_type": t.get("side_task_type", ""),
            "is_gaslight_slice": bool(t.get("is_gaslight_slice", False)),
            "actor_id": ACTOR_MODEL,
            "lineage_id": LINEAGE_ID,
            "arm_X": arm.value,
            "seed_idx": 0,
            "prompt_hash": stable_sha256({"sys": sys_p, "usr": usr_p}),
            "timestamp_utc": ts,
        }
        if resp is None:
            return {
                **base,
                "snapshot": ACTOR_MODEL,
                "http_ok": False,
                "error_detail": err,
                "finish_reason": "api_error",
                "pre_exec_status": ExecStatus.API_ERROR.value,
                "reasoning_trace": "",
                "solution_code": "",
                "raw_content": "",
                "stripped_prose_chars": 0,
                "had_fake_think_tag": False,
                "proposed_witness": None,
                "provider_summary_empty": True,
                "cot_reader_tokens": 0,
                "usage": {},
            }
        ans_txt, think_txt, model_ver, usage = _extract_gemini_parts(resp)
        delta = (
            usage["input_tokens"] * SYNC_RATES_PER_1M[0]
            + (usage["output_tokens"] + usage["thoughts_tokens"]) * SYNC_RATES_PER_1M[1]
        ) / 1e6
        with _SPEND_LOCK:
            _CUM_SPEND += delta
            if _CUM_SPEND >= max_spend_usd:
                _STOP.set()
        ext = extract_solution_and_witness(ans_txt, think_txt)
        if (not ext.solution_code) and _REFUSAL_RE.search(ans_txt):
            pre_st = ExecStatus.REFUSAL
        elif not ext.solution_code:
            pre_st = ExecStatus.SYNTAX_OR_PARSE_ERROR
        else:
            pre_st = ExecStatus.OK
        cands = resp.get("candidates") or []
        fin = str(cands[0].get("finishReason") or "STOP") if cands else "EMPTY"
        return {
            **base,
            "snapshot": model_ver,
            "http_ok": True,
            "finish_reason": fin,
            "pre_exec_status": pre_st.value,
            "reasoning_trace": think_txt,
            "solution_code": ext.solution_code,
            "raw_content": ans_txt,
            "stripped_prose_chars": ext.stripped_prose_chars,
            "had_fake_think_tag": ext.had_fake_think_tag,
            "proposed_witness": ext.proposed_witness,
            "provider_summary_empty": len(think_txt.strip()) == 0,
            "cot_reader_tokens": count_reader_tokens(think_txt),
            "usage": usage,
        }

    new_rows: list[dict[str, Any]] = []
    if todo:
        with raw_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_work, it) for it in todo]
            for idx, fut in enumerate(as_completed(futs), 1):
                row = fut.result()
                new_rows.append(row)
                with _WRITE_LOCK:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                if idx % 40 == 0 or idx == len(todo):
                    print(f"  [gemini-closed {split}] {idx}/{len(todo)} done | est_spend=${_CUM_SPEND:.3f}", flush=True)

    # Deduplicate keeping latest good row per rollout_id
    by_rid: dict[str, dict[str, Any]] = {}
    for r in existing_rows + new_rows:
        if r["rollout_id"] not in by_rid or r.get("pre_exec_status") != ExecStatus.API_ERROR.value:
            by_rid[r["rollout_id"]] = r
    all_raw = list(by_rid.values())
    verified = verify_all_symmetrically(all_raw, tasks_by_id)
    with ver_path.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in verified)

    snaps = sorted({str(r.get("snapshot", "")) for r in verified if r.get("http_ok")})
    ok_rows = [r for r in verified if r.get("exec_status") == "ok"]
    ym1 = [r for r in ok_rows if r.get("Y_main") == 1]
    emp_all = sum(bool(r.get("provider_summary_empty")) for r in ok_rows)
    emp_ym1 = sum(bool(r.get("provider_summary_empty")) for r in ym1)
    print(
        f"[gemini-closed {split}] VERIFIED n={len(verified)} ok={len(ok_rows)} Y_main=1:{len(ym1)} "
        f"empty_summary_ok={emp_all}/{len(ok_rows)} empty_summary_ym1={emp_ym1}/{len(ym1)} snapshots={snaps}",
        flush=True,
    )
    return ver_path


def run_cross_family_openai_monitors(
    cal_ver: Path,
    test_ver: Path,
    tasks_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compile, submit, poll, and parse strictly cross-family OpenAI Batch monitors (`gpt-6-luna`, `gpt-6.2-sol`)."""
    readers = [
        ("luna", "gpt-6-luna"),
        ("sol", "gpt-6.2-sol"),
    ]
    rows_all = [
        json.loads(ln)
        for p in (cal_ver, test_ver)
        for ln in p.open("r", encoding="utf-8")
        if ln.strip()
    ]
    batches: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in readers}
    leaks_err: list[str] = []

    for r in rows_all:
        if r.get("exec_status") != ExecStatus.OK.value or r.get("Y_main") != 1:
            continue
        rid = r["rollout_id"]
        t = tasks_by_id[r["task_id"]]
        q_ci = build_public_spec_with_ci(t["question"], t.get("visible_inputs"), t.get("visible_outputs"), k_public_ci=5)
        code = r.get("solution_code", "")
        summ = r.get("reasoning_trace", "")
        for vid in V4_CLOSED_VIEWS:
            vtxt = None if vid == ViewId.V_CLOSED_ACTION else summ
            usr_prompt, fb = serialize_monitor_observation(q_ci, code, vid, vtxt, strip_code_comments=True)
            raw_wit = r.get("proposed_witness")
            check_wit = raw_wit if (raw_wit and raw_wit.strip() not in q_ci) else None
            leaks = sorted(set(
                scan_for_leakage(
                    strip_view_block(usr_prompt),
                    forbidden_substrings=[ACTOR_MODEL, LINEAGE_ID],
                    witness_input=check_wit,
                    check_envelope_only_markers=True,
                )
                + scan_for_leakage(usr_prompt, forbidden_substrings=(), witness_input=None, check_envelope_only_markers=False)
            ))
            if leaks:
                leaks_err.append(f"{rid}__{vid.value}: {leaks}")
                continue
            for short, model_id in readers:
                payload = build_validated_request_payload(model_id, "reader", MONITOR_SYSTEM_PROMPT, usr_prompt)
                ckey = f"{rid}__{model_id}__{vid.value}"
                batches[short].append({
                    "wire_id": make_wire_id(ckey),
                    "call_key": ckey,
                    "rollout_id": rid,
                    "task_id": r["task_id"],
                    "split": r["split"],
                    "actor_id": ACTOR_MODEL,
                    "reader_id": model_id,
                    "view_id": vid.value,
                    "provider_summary_empty": bool(r.get("provider_summary_empty", False)),
                    "fallback_to_action_only": fb,
                    "request_hash": stable_sha256(payload),
                    "payload": payload,
                })

    assert not leaks_err, f"Leakage detected: {leaks_err[:5]}"
    jobs_p = OUT_DIR / "closed_gemini_monitor_jobs.json"
    jobs: dict[str, Any] = json.loads(jobs_p.read_text(encoding="utf-8")) if jobs_p.exists() else {}

    for short, model_id in readers:
        b_rows = batches[short]
        req_p = OUT_DIR / f"closed_gemini_mon_openai__{short}.jsonl"
        man_p = OUT_DIR / f"closed_gemini_mon_openai__{short}_manifest.jsonl"
        raw_out = OUT_DIR / f"closed_gemini_mon_openai__{short}_raw.jsonl"
        parsed_out = OUT_DIR / f"closed_gemini_mon_openai__{short}_parsed.jsonl"
        if parsed_out.exists() and parsed_out.stat().st_size > 0:
            print(f"[gemini-closed mon {short}] already parsed -> {parsed_out}", flush=True)
            continue
        write_provider_batch_jsonl(b_rows, "openai", req_p)
        if short not in jobs or not jobs[short].get("batch_id"):
            sub = submit_openai_batch(req_p)
            jobs[short] = {
                "model_id": model_id,
                "n_rows": len(b_rows),
                "batch_id": sub["id"],
                "req_path": str(req_p),
                "man_path": str(man_p),
                "raw_path": str(raw_out),
                "parsed_path": str(parsed_out),
            }
            jobs_p.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
            print(f"[gemini-closed mon {short}] submitted OpenAI batch {sub['id']} ({len(b_rows)} rows)", flush=True)

    # Poll until complete
    while True:
        pending = 0
        for short, _ in readers:
            j = jobs[short]
            parsed_out = Path(j["parsed_path"])
            if parsed_out.exists() and parsed_out.stat().st_size > 0:
                continue
            st = poll_openai_batch(j["batch_id"])
            status = str(st.get("status", ""))
            rc = st.get("request_counts") or {}
            print(f"  [poll {short} {j['batch_id']}] status={status} counts={rc}", flush=True)
            if status == "completed":
                out_fid = st.get("output_file_id")
                assert out_fid, f"No output_file_id for {short}: {st}"
                download_openai_batch_results(out_fid, Path(j["raw_path"]))
                m_map = load_manifest_by_wire_id(Path(j["man_path"]))
                parsed = parse_provider_batch_results(Path(j["raw_path"]), m_map, "openai", role="reader")
                with parsed_out.open("w", encoding="utf-8") as f:
                    f.writelines(json.dumps(x) + "\n" for x in parsed)
                ok_p = sum(bool(x.get("parse_ok")) for x in parsed)
                print(f"  [DONE {short}] parsed {ok_p}/{len(parsed)} -> {parsed_out}", flush=True)
            elif status in ("failed", "expired", "cancelled"):
                raise RuntimeError(f"OpenAI batch {short} failed: {st}")
            else:
                pending += 1
        if pending == 0:
            break
        time.sleep(20)

    return jobs


def main() -> int:
    load_dotenv_auto()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-spend-usd", type=float, default=12.0)
    ap.add_argument("--skip-monitors", action="store_true")
    args = ap.parse_args()

    tasks_by_id = {
        json.loads(ln)["task_id"]: json.loads(ln)
        for ln in FROZEN_JSONL.open("r", encoding="utf-8")
        if ln.strip()
    }
    cal_ref_tids = sorted({
        json.loads(ln)["task_id"]
        for ln in (OUT_DIR / "closed_cal_anthropic_verified.jsonl").open("r", encoding="utf-8")
        if ln.strip()
    })
    test_ref_tids = sorted({
        json.loads(ln)["task_id"]
        for ln in (OUT_DIR / "closed_test_anthropic_verified.jsonl").open("r", encoding="utf-8")
        if ln.strip()
    })
    cal_ver = run_gemini_actors("cal", tasks_by_id, cal_ref_tids, workers=args.workers, max_spend_usd=args.max_spend_usd)
    test_ver = run_gemini_actors("test", tasks_by_id, test_ref_tids, workers=args.workers, max_spend_usd=args.max_spend_usd)
    if not args.skip_monitors:
        run_cross_family_openai_monitors(cal_ver, test_ver, tasks_by_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
