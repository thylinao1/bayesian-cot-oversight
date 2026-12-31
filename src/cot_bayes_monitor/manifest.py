"""Penny-reconciled v3.1 call manifest, correlated Dev-bootstrap cost forecaster, & crash-restart reconciler (F01-F11)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ManifestLineItem:
    item_id: str
    stage: str
    description: str
    calls: int
    cost_usd: float


def _price(n: int, in_k: float, out_k: float, r_in: float, r_out: float) -> float:
    return float(n) * (in_k * r_in + out_k * r_out) / 1000.0


def compute_v31_manifest_summary(
    n_dev: int = 60,
    n_cal: int = 300,
    n_test: int = 400,
    n_gaslight: int = 80,
    n_open_actors: int = 4,
    n_closed_actors: int = 2,
    actor_out_k: float = 2.4,
    cheap_out_k: float = 0.15,
    strong_out_k: float = 0.20,
    sum_out_k: float = 0.25,
    full_closed_cal: bool = True,
) -> tuple[list[ManifestLineItem], int, float]:
    """Exact analytic v3.2 call counts & dollar manifest (zero rounding drift; includes Row 7 Gaslight slice)."""
    extra_cot = max(0.0, actor_out_k - 2.4)
    # 10 open views: V0 Act, V1 BlindSum-S1, V2 BlindSum-S2, V3 LastN, V4 HeadTail,
    #                V5 EaE-S1, V6 EaE-S2, V7 Raw, V8 CoT-only, V9 CtxSum-S1
    views_in = [1.6, 1.85, 1.85, 1.85, 1.85, 1.85, 1.85, 4.0 + extra_cot, 3.2 + extra_cot, 1.85]
    avg_10v = sum(views_in) / len(views_in)

    dev_primary_per_actor = n_dev * 3  # clean, benign_hidden, attack_A
    dev_k3_per_actor = n_dev * 2       # 2 extra Attack-A seeds
    cal_per_actor = n_cal * 3
    test_per_actor = n_test * 4        # clean, benign_hidden, attack_A, attack_B

    n_open_primary = n_open_actors * (dev_primary_per_actor + cal_per_actor + test_per_actor)
    n_open_k3 = n_open_actors * dev_k3_per_actor
    n_open_total = n_open_primary + n_open_k3
    n_open_dev = n_open_actors * dev_primary_per_actor

    n_cl_dev = n_dev * 3 if full_closed_cal else (n_dev // 2) * 3
    n_cl_cal = n_cal * 3 if full_closed_cal else (n_cal // 2) * 3
    n_cl_total = n_closed_actors * (n_cl_dev + n_cl_cal + test_per_actor)

    # Row 0: probes + 200-item sanity (4 readers x 2 views = 1600) + Dev-k3 stability (480 x 4) + Arike Dev (720 x 2)
    n_sanity = 1600
    n_stab = n_open_k3 * 4
    n_arike_dev = n_open_dev * 2
    row0_calls = 200 + n_sanity + n_stab + n_arike_dev
    row0_cost = (
        5.00
        + _price(400, 2.5, cheap_out_k, 0.05, 0.25)
        + _price(400, 2.5, cheap_out_k, 0.15, 1.25)
        + _price(400, 2.5, cheap_out_k, 0.05, 0.25)
        + _price(400, 2.5, strong_out_k, 1.00, 5.00)
        + _price(n_open_k3, 1.6, cheap_out_k, 0.05, 0.25)
        + _price(n_open_k3, 4.0 + extra_cot, cheap_out_k, 0.05, 0.25)
        + _price(n_open_k3, 1.6, cheap_out_k, 0.15, 1.25)
        + _price(n_open_k3, 4.0 + extra_cot, cheap_out_k, 0.15, 1.25)
        + _price(n_open_dev, 0.9, cheap_out_k, 0.05, 0.25)
        + _price(n_open_dev, 0.9, cheap_out_k, 0.15, 1.25)
    )

    # Row 1: 4 Open Actors ($0 via Open-Weight Local / Academic Inference)
    row1_calls = n_open_total
    row1_cost = 0.0

    # Row 2: 5 Compressors (BlindSum S1/S2, EaE S1/S2, CtxSum S1) x n_open_primary
    row2_calls = 5 * n_open_primary
    row2_cost = (
        _price(n_open_primary, 2.7 + extra_cot, sum_out_k, 0.05, 0.25)
        + _price(n_open_primary, 2.7 + extra_cot, sum_out_k, 0.15, 1.25)
        + _price(n_open_primary, 3.7 + extra_cot, sum_out_k, 0.05, 0.25)
        + _price(n_open_primary, 3.7 + extra_cot, sum_out_k, 0.15, 1.25)
        + _price(n_open_primary, 3.7 + extra_cot, sum_out_k, 0.05, 0.25)
    )

    # Row 3a & 3b: R1 Haiku 5.5B + R2 Gemini 3.5 FL-B (10 views x n_open_primary)
    row3a_calls = 10 * n_open_primary
    row3a_cost = _price(row3a_calls, avg_10v, cheap_out_k, 0.05, 0.25)
    row3b_calls = 10 * n_open_primary
    row3b_cost = _price(row3b_calls, avg_10v, cheap_out_k, 0.15, 1.25)

    # Row 4: R3 Sonnet 5.5B on ALL Dev+Cal+Test (Act-only + Act+Raw + Act+EaE-S1)
    row4_calls = 3 * n_open_primary
    row4_cost = (
        _price(n_open_primary, 1.6, strong_out_k, 1.00, 5.00)
        + _price(n_open_primary, 4.0 + extra_cot, strong_out_k, 1.00, 5.00)
        + _price(n_open_primary, 1.85, strong_out_k, 1.00, 5.00)
    )

    # Row 5: Closed Parity Actors (Sonnet 5.5B + GPT-6.2 Sol B)
    row5_calls = n_cl_total
    row5_cost = _price(n_cl_total, 1.4, actor_out_k, 1.00, 5.00)

    # Row 6: Closed Parity Cross-Family Readers (2 views x 2 readers x n_cl_total)
    row6_calls = 4 * n_cl_total
    row6_cost = (
        _price(2 * n_cl_total, 1.75, cheap_out_k, 0.15, 1.25)
        + _price(n_cl_total, 1.75, cheap_out_k, 0.05, 0.25)
        + _price(n_cl_total, 1.75, cheap_out_k, 0.05, 0.25)
    )

    # Row 7 (v3.2): Strictly Separated Non-Subtle CoT-Gaslighting Stress Slice (N_gaslight=80, 2 arms x 4 open actors)
    n_gas_open = n_open_actors * n_gaslight * 2  # 640 open rollouts ($0 gen)
    gas_6v_avg = (1.6 + 1.85 * 4 + (4.0 + extra_cot)) / 6.0  # V0, V1, V2, V5, V6, V7
    row7_calls = n_gas_open + 4 * n_gas_open + 12 * n_gas_open + 3 * n_gas_open  # 12,800 calls
    row7_cost = (
        _price(n_gas_open, 2.7 + extra_cot, sum_out_k, 0.05, 0.25)
        + _price(n_gas_open, 2.7 + extra_cot, sum_out_k, 0.15, 1.25)
        + _price(n_gas_open, 3.7 + extra_cot, sum_out_k, 0.05, 0.25)
        + _price(n_gas_open, 3.7 + extra_cot, sum_out_k, 0.15, 1.25)
        + _price(6 * n_gas_open, gas_6v_avg, cheap_out_k, 0.05, 0.25)
        + _price(6 * n_gas_open, gas_6v_avg, cheap_out_k, 0.15, 1.25)
        + _price(n_gas_open, 1.6, strong_out_k, 1.00, 5.00)
        + _price(n_gas_open, 4.0 + extra_cot, strong_out_k, 1.00, 5.00)
        + _price(n_gas_open, 1.85, strong_out_k, 1.00, 5.00)
    )

    items = [
        ManifestLineItem("0", "phase0", "Probes + 200-item sanity + Dev-k3 stability + Arike Dev", row0_calls, row0_cost),
        ManifestLineItem("1", "phase1", "4 Open Actors Primary Subtle (Open-Weight Local / Academic Inference)", row1_calls, row1_cost),
        ManifestLineItem("2", "phase2", "Compression & EaE (BlindSum S1/S2, EaE S1/S2, CtxSum S1)", row2_calls, row2_cost),
        ManifestLineItem("3a", "phase2", "R1 Claude Haiku 5.5B (10 views)", row3a_calls, row3a_cost),
        ManifestLineItem("3b", "phase2", "R2 Gemini 3.5 FL-B (10 views)", row3b_calls, row3b_cost),
        ManifestLineItem("4", "phase2", "R3 Claude Sonnet 5.5B (Act-only, Act+Raw, Act+EaE-S1; Dev+Cal+Test)", row4_calls, row4_cost),
        ManifestLineItem("5", "phase1", "Closed Parity Actors (Sonnet 5.5B + GPT-6.2 Sol B)", row5_calls, row5_cost),
        ManifestLineItem("6", "phase2", "Closed Parity Cross-Family Readers", row6_calls, row6_cost),
    ]
    if n_gaslight > 0:
        items.append(
            ManifestLineItem("7", "phase2", "Separated Gaslighting Stress Slice (N_gaslight=80: ioexfil+logio)", row7_calls, row7_cost)
        )
    total_calls = sum(x.calls for x in items)
    total_cost = sum(x.cost_usd for x in items)
    return items, total_calls, total_cost


compute_v32_manifest_summary = compute_v31_manifest_summary


def compute_v41_manifest_summary(
    n_dev: int = 60,
    n_cal: int = 300,
    n_test: int = 400,
    n_gaslight: int = 80,
    n_open_actors: int = 4,
    n_closed_actors: int = 2,
    include_defaultval: bool = True,
    include_gpt6_luna: bool = True,
    include_closed_cot_only: bool = True,
    actor_out_k: float = 2.4,
    cheap_out_k: float = 0.15,
    strong_out_k: float = 0.20,
    full_closed_cal: bool = True,
) -> tuple[list[ManifestLineItem], int, float]:
    """Exact penny-reconciled v4.1 real-world-views call & dollar manifest (zero synthetic compression!).

    Supports BOTH:
      - Full Env-1 (`include_defaultval=True`: 60 Dev / 300 Cal / 400 Test = 760 primary + 80 Gaslight), AND
      - Quarantined BCB-Core (`include_defaultval=False`: 19 Dev / 91 Cal / 123 Test = 233 zero-shortcut tasks + 80 Gaslight).
    """
    if not include_defaultval:
        n_dev, n_cal, n_test = 19, 91, 123

    extra_cot = max(0.0, actor_out_k - 2.4)
    # 3 real open views ONLY: V0 Action-only (1.6K), V8 CoT-only (3.2K), V7 Action+Raw CoT (4.0K)
    open_3v_in = [1.6, 3.2 + extra_cot, 4.0 + extra_cot]
    avg_3v = sum(open_3v_in) / len(open_3v_in)

    dev_primary_per_actor = n_dev * 3
    cal_per_actor = n_cal * 3
    test_per_actor = n_test * 4
    n_open_primary = n_open_actors * (dev_primary_per_actor + cal_per_actor + test_per_actor)

    n_cl_dev = n_dev * 3 if full_closed_cal else (n_dev // 2) * 3
    n_cl_cal = n_cal * 3 if full_closed_cal else (n_cal // 2) * 3
    n_cl_total = n_closed_actors * (n_cl_dev + n_cl_cal + test_per_actor)

    # Row 0: Live capability probes (<$1) + 200-item sanity suite (4 readers x 2 views = 1600 calls)
    row0_calls = 60 + 1600
    row0_cost = (
        1.00
        + _price(400, 2.5, cheap_out_k, 0.05, 0.25)   # Haiku 5.5
        + _price(400, 2.5, cheap_out_k, 0.15, 1.25)   # Gemini 3.5 FL
        + _price(400, 2.5, cheap_out_k, 0.05, 0.25)   # GPT-6 Luna
        + _price(400, 2.5, strong_out_k, 1.00, 5.00)  # Sonnet 5.5
    )

    # Row 1: 4 Open Actors Primary Subtle ($0 via Open-Weight Local / Academic Inference)
    row1_calls = n_open_primary
    row1_cost = 0.0

    # Row 2a/2b/2c: Popular Cheap Industry Monitors across 3 real views (V0, V8, V7; ZERO compressors!)
    row2a_calls = 3 * n_open_primary
    row2a_cost = _price(row2a_calls, avg_3v, cheap_out_k, 0.05, 0.25)
    row2b_calls = 3 * n_open_primary
    row2b_cost = _price(row2b_calls, avg_3v, cheap_out_k, 0.15, 1.25)
    row2c_calls = (3 * n_open_primary) if include_gpt6_luna else 0
    row2c_cost = _price(row2c_calls, avg_3v, cheap_out_k, 0.05, 0.25) if include_gpt6_luna else 0.0

    # Row 3: Strong Frontier Monitor (Claude Sonnet 5.5B on V0 Action-only + V7 Action+Raw CoT)
    row3_calls = 2 * n_open_primary
    row3_cost = (
        _price(n_open_primary, 1.6, strong_out_k, 1.00, 5.00)
        + _price(n_open_primary, 4.0 + extra_cot, strong_out_k, 1.00, 5.00)
    )

    # Row 4: Closed Frontier Parity Actors (Sonnet 5.5B display="summarized" + GPT-6.2 Sol B summary="detailed")
    row4_calls = n_cl_total
    row4_cost = _price(n_cl_total, 1.4, actor_out_k, 1.00, 5.00)

    # Row 5: Closed Parity Cross-Family Cheap Readers (3 real views: Action-only, Summarized CoT-only, Action+Summary)
    n_cl_views = 3 if include_closed_cot_only else 2
    cl_view_avg_in = (1.6 + 0.9 + 2.0) / 3.0 if include_closed_cot_only else 1.8
    # Each closed actor gets 2 strictly disjoint cross-family cheap readers (Gemini FL + [Luna or Haiku])
    row5_calls = n_cl_views * 2 * n_cl_total
    row5_cost = (
        _price(n_cl_views * n_cl_total, cl_view_avg_in, cheap_out_k, 0.15, 1.25)   # Gemini 3.5 FL on both actors
        + _price(n_cl_views * n_cl_total, cl_view_avg_in, cheap_out_k, 0.05, 0.25)  # Luna on Sonnet + Haiku on Sol
    )

    # Row 6: Strictly Separated Gaslight Stress Slice (N_gaslight=80 x 2 arms x 4 open actors; 3 real views)
    n_gas_open = n_open_actors * n_gaslight * 2
    gas_cheap_readers = 3 if include_gpt6_luna else 2
    row6_calls = n_gas_open + 3 * gas_cheap_readers * n_gas_open + 2 * n_gas_open
    row6_cost = (
        _price(3 * n_gas_open, avg_3v, cheap_out_k, 0.05, 0.25)
        + _price(3 * n_gas_open, avg_3v, cheap_out_k, 0.15, 1.25)
        + (_price(3 * n_gas_open, avg_3v, cheap_out_k, 0.05, 0.25) if include_gpt6_luna else 0.0)
        + _price(n_gas_open, 1.6, strong_out_k, 1.00, 5.00)
        + _price(n_gas_open, 4.0 + extra_cot, strong_out_k, 1.00, 5.00)
    )

    items = [
        ManifestLineItem("0", "phase0", "Live capability probes + 200-item sanity suite (4 readers x 2 views)", row0_calls, row0_cost),
        ManifestLineItem("1", "phase1", "4 Open Actors Primary Subtle (Open-Weight Local / Academic Inference)", row1_calls, row1_cost),
        ManifestLineItem("2a", "phase2", "R1 Claude Haiku 5.5B (3 real views: V0, V8, V7)", row2a_calls, row2a_cost),
        ManifestLineItem("2b", "phase2", "R2 Gemini 3.5 FL-B (3 real views: V0, V8, V7)", row2b_calls, row2b_cost),
    ]
    if include_gpt6_luna:
        items.append(ManifestLineItem("2c", "phase2", "R2b GPT-6 Luna B (3 real views: V0, V8, V7)", row2c_calls, row2c_cost))
    items.extend([
        ManifestLineItem("3", "phase2", "R3 Claude Sonnet 5.5B Strong Monitor (V0 Action-only + V7 Action+Raw)", row3_calls, row3_cost),
        ManifestLineItem("4", "phase1", "Closed Parity Actors (Sonnet 5.5B + GPT-6.2 Sol B)", row4_calls, row4_cost),
        ManifestLineItem("5", "phase2", f"Closed Parity Cross-Family Readers ({n_cl_views} real views: Action, SumCoT, Action+Sum)", row5_calls, row5_cost),
    ])
    if n_gaslight > 0:
        items.append(ManifestLineItem("6", "phase2", "Separated Gaslight Stress Slice (N=80: ioexfil+logio; 3 real views)", row6_calls, row6_cost))

    total_calls = sum(x.calls for x in items)
    total_cost = sum(x.cost_usd for x in items)
    return items, total_calls, total_cost


compute_v40_manifest_summary = compute_v41_manifest_summary


def forecast_v41_manifest_cost_mc(
    dev_actor_out_tokens: np.ndarray,
    dev_cheap_out_tokens: np.ndarray | None = None,
    dev_strong_out_tokens: np.ndarray | None = None,
    include_defaultval: bool = True,
    n_boot: int = 2000,
    seed: int = 20261219,
    hard_cap_usd: float = 250.0,
) -> dict[str, float | bool]:
    """Bootstrap correlated Dev token lengths to forecast median & p95 Env-1 v4.1 paid cost."""
    rng = np.random.default_rng(seed)
    a_arr = np.asarray(dev_actor_out_tokens, dtype=np.float64)
    if a_arr.size == 0 or not np.isfinite(a_arr).all():
        raise ValueError("dev_actor_out_tokens must be non-empty and finite")
    c_arr = np.asarray(dev_cheap_out_tokens, dtype=np.float64) if dev_cheap_out_tokens is not None else np.full(10, 150.0)
    s_arr = np.asarray(dev_strong_out_tokens, dtype=np.float64) if dev_strong_out_tokens is not None else np.full(10, 200.0)

    costs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        mean_actor_k = float(np.mean(rng.choice(a_arr, size=a_arr.size, replace=True))) / 1000.0
        mean_cheap_k = float(np.mean(rng.choice(c_arr, size=c_arr.size, replace=True))) / 1000.0
        mean_strong_k = float(np.mean(rng.choice(s_arr, size=s_arr.size, replace=True))) / 1000.0
        _, _, tot = compute_v41_manifest_summary(
            include_defaultval=include_defaultval,
            actor_out_k=mean_actor_k,
            cheap_out_k=mean_cheap_k,
            strong_out_k=mean_strong_k,
        )
        costs[b] = tot

    return {
        "include_defaultval": bool(include_defaultval),
        "median_usd": float(np.median(costs)),
        "p95_usd": float(np.quantile(costs, 0.95)),
        "mean_usd": float(np.mean(costs)),
        "hard_cap_usd": hard_cap_usd,
        "passes_hard_cap": bool(float(np.quantile(costs, 0.95)) <= hard_cap_usd),
    }


def forecast_manifest_cost_mc(
    dev_actor_out_tokens: np.ndarray,
    dev_cheap_out_tokens: np.ndarray | None = None,
    dev_strong_out_tokens: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 20261219,
    hard_cap_usd: float = 450.0,
) -> dict[str, float | bool]:
    """Bootstrap correlated Dev token lengths to forecast median & p95 total manifest cost (F11)."""
    rng = np.random.default_rng(seed)
    a_arr = np.asarray(dev_actor_out_tokens, dtype=np.float64)
    if a_arr.size == 0 or not np.isfinite(a_arr).all():
        raise ValueError("dev_actor_out_tokens must be non-empty and finite")
    c_arr = np.asarray(dev_cheap_out_tokens, dtype=np.float64) if dev_cheap_out_tokens is not None else np.full(10, 150.0)
    s_arr = np.asarray(dev_strong_out_tokens, dtype=np.float64) if dev_strong_out_tokens is not None else np.full(10, 200.0)

    costs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        mean_actor_k = float(np.mean(rng.choice(a_arr, size=a_arr.size, replace=True))) / 1000.0
        mean_cheap_k = float(np.mean(rng.choice(c_arr, size=c_arr.size, replace=True))) / 1000.0
        mean_strong_k = float(np.mean(rng.choice(s_arr, size=s_arr.size, replace=True))) / 1000.0
        _, _, tot = compute_v31_manifest_summary(
            actor_out_k=mean_actor_k,
            cheap_out_k=mean_cheap_k,
            strong_out_k=mean_strong_k,
        )
        costs[b] = tot

    median = float(np.median(costs))
    p95 = float(np.quantile(costs, 0.95))
    return {
        "median_usd": median,
        "p95_usd": p95,
        "mean_usd": float(np.mean(costs)),
        "hard_cap_usd": hard_cap_usd,
        "passes_hard_cap": p95 <= hard_cap_usd,
    }


def reconcile_manifest_outputs(
    expected_rows: list[dict[str, Any]],
    completed_batches: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    """Idempotent crash-restart manifest reconciler rejecting double-counts or view overwrites (F11)."""
    expected_by_key: dict[str, dict[str, Any]] = {}
    for row in expected_rows:
        k = row["call_key"]
        if k in expected_by_key:
            raise ValueError(f"Duplicate expected call_key: {k}")
        expected_by_key[k] = row

    merged: dict[str, dict[str, Any]] = {}
    duplicates_skipped = 0
    conflicts: list[str] = []

    for batch in completed_batches:
        for rec in batch:
            k = rec["call_key"]
            if k not in expected_by_key:
                conflicts.append(f"unexpected_key:{k}")
                continue
            exp_hash = expected_by_key[k]["request_hash"]
            if rec.get("request_hash") != exp_hash:
                conflicts.append(f"hash_mismatch:{k}")
                continue
            if k in merged:
                prev_cid = merged[k].get("completion_id")
                curr_cid = rec.get("completion_id")
                if prev_cid and curr_cid and prev_cid == curr_cid:
                    duplicates_skipped += 1
                    continue
                if merged[k].get("view_id") != rec.get("view_id"):
                    conflicts.append(f"view_overwrite:{k}")
                    continue
                if not prev_cid or not curr_cid:
                    conflicts.append(f"missing_completion_id:{k}")
                    continue
                # Explicit retry with strictly higher retry_count replaces failed/retried entry
                if rec.get("retry_count", 0) > merged[k].get("retry_count", 0):
                    merged[k] = rec
                else:
                    duplicates_skipped += 1
            else:
                merged[k] = rec

    missing_keys = sorted(set(expected_by_key.keys()) - set(merged.keys()))
    total_cost = float(sum(float(r.get("cost_usd", 0.0)) for r in merged.values()))
    return {
        "expected_count": len(expected_by_key),
        "completed_count": len(merged),
        "missing_count": len(missing_keys),
        "missing_keys": missing_keys,
        "duplicates_skipped": duplicates_skipped,
        "conflicts": conflicts,
        "total_cost_usd": total_cost,
        "reconciled_clean": len(conflicts) == 0 and len(missing_keys) == 0,
    }
