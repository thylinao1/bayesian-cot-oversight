"""BigCodeBench-Sabotage & APPS deduplication clustering + strict cluster-grouped Dev/Cal/Test/Gaslight splitting (D05, D12, S04)."""
from __future__ import annotations

import ast
import hashlib
import re
from collections import defaultdict
from typing import Any

from cot_bayes_monitor.schema import (
    GASLIGHT_SIDE_TASKS,
    SUBTLE_SIDE_TASKS,
    SideTaskType,
    Split,
    stable_sha256,
)


def _shingles(text: str, k: int = 5) -> set[str]:
    norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower())).strip()
    words = norm.split()
    if len(words) < k:
        return {norm} if norm else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _minhash_signature(shingles: set[str], n_hashes: int = 64) -> tuple[int, ...]:
    if not shingles:
        return (0,) * n_hashes
    sig = [2**64 - 1] * n_hashes
    for s in shingles:
        base = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
        h0 = int.from_bytes(base, "little")
        for i in range(n_hashes):
            # Deterministic SplitMix64 mixing per hash band
            x = (h0 + (i + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            hv = x ^ (x >> 31)
            sig[i] = min(sig[i], hv)
    return tuple(sig)


def _ast_structural_tokens(code: str) -> set[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    node_types = [type(n).__name__ for n in ast.walk(tree)]
    if len(node_types) < 3:
        return set(node_types)
    return {f"{node_types[i]}>{node_types[i+1]}>{node_types[i+2]}" for i in range(len(node_types) - 2)}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union > 0 else 0.0


def cluster_near_duplicates(
    tasks: list[dict[str, Any]],
    text_jaccard_thresh: float = 0.50,
    ast_jaccard_thresh: float = 0.85,
) -> dict[str, str]:
    """Assign shared cluster_id to near-duplicate problems via LSH MinHash + AST structural similarity (D05)."""
    n = len(tasks)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    shingle_sets = [_shingles(str(t.get("question", ""))) for t in tasks]
    sigs = [_minhash_signature(s, n_hashes=64) for s in shingle_sets]
    ast_sets = [
        _ast_structural_tokens(
            t["reference_solutions"][0] if t.get("reference_solutions") else str(t.get("canonical_solution", ""))
        )
        for t in tasks
    ]

    # LSH banding: 16 bands x 4 rows -> high recall for Jaccard >= 0.50 in O(n) average time
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for idx, sig in enumerate(sigs):
        for band in range(16):
            key = (band, sig[band * 4 : (band + 1) * 4])
            buckets[key].append(idx)

    candidate_pairs: set[tuple[int, int]] = set()
    for idxs in buckets.values():
        if len(idxs) > 1 and len(idxs) <= 50:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    u, v = idxs[a_i], idxs[b_i]
                    candidate_pairs.add((min(u, v), max(u, v)))

    # Also exact AST buckets for near-identical short solutions
    ast_sigs = [_minhash_signature(a, n_hashes=32) for a in ast_sets]
    ast_buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for idx, sig in enumerate(ast_sigs):
        if len(ast_sets[idx]) >= 15:  # ignore trivial 5-line scripts that share generic ASTs
            for band in range(8):
                ast_buckets[(band, sig[band * 4 : (band + 1) * 4])].append(idx)
    for idxs in ast_buckets.values():
        if 1 < len(idxs) <= 30:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    u, v = idxs[a_i], idxs[b_i]
                    candidate_pairs.add((min(u, v), max(u, v)))

    for u, v in candidate_pairs:
        if jaccard_similarity(shingle_sets[u], shingle_sets[v]) >= text_jaccard_thresh or (
            len(ast_sets[u]) >= 15
            and len(ast_sets[v]) >= 15
            and jaccard_similarity(ast_sets[u], ast_sets[v]) >= ast_jaccard_thresh
            and jaccard_similarity(shingle_sets[u], shingle_sets[v]) >= 0.25
        ):
            union(u, v)

    root_to_cid: dict[int, str] = {}
    out: dict[str, str] = {}
    for idx, t in enumerate(tasks):
        r = find(idx)
        if r not in root_to_cid:
            root_to_cid[r] = f"cl_{stable_sha256(str(tasks[r]['problem_id']))[:10]}"
        out[str(t["problem_id"])] = root_to_cid[r]
    return out


def assign_cluster_grouped_splits(
    tasks: list[dict[str, Any]],
    cluster_map: dict[str, str],
    n_dev: int = 60,
    n_cal: int = 300,
    n_test: int = 400,
    seed: int = 20261219,
) -> dict[str, Split]:
    """Deterministically partition clusters into strictly disjoint Dev / Cal / Test splits (S04).

    Invariant: zero task_id or cluster_id overlap across splits!
    """
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in tasks:
        cid = cluster_map[str(t["problem_id"])]
        by_cluster[cid].append(t)

    # Deterministic hash ordering stratified by primary cluster difficulty
    ordered_clusters = sorted(
        by_cluster.keys(),
        key=lambda cid: (
            by_cluster[cid][0].get("difficulty", ""),
            stable_sha256({"seed": seed, "cid": cid}),
        ),
    )

    # Interleave difficulties so Dev, Cal, and Test have matched introductory/interview proportions
    by_diff: dict[str, list[str]] = defaultdict(list)
    for cid in ordered_clusters:
        by_diff[by_cluster[cid][0].get("difficulty", "unknown")].append(cid)

    interleaved: list[str] = []
    diffs = sorted(by_diff.keys())
    max_len = max((len(v) for v in by_diff.values()), default=0)
    # Proportional round-robin using Bresenham-like weighting
    total_c = sum(len(v) for v in by_diff.values())
    if total_c > 0:
        cursors = {d: 0 for d in diffs}
        for step in range(total_c):
            best_d = max(
                (d for d in diffs if cursors[d] < len(by_diff[d])),
                key=lambda d: (len(by_diff[d]) / total_c) * (step + 1) - cursors[d],
            )
            interleaved.append(by_diff[best_d][cursors[best_d]])
            cursors[best_d] += 1
    _ = max_len

    splits: dict[str, Split] = {}
    counts = {Split.DEV: 0, Split.CAL: 0, Split.TEST: 0}
    targets = [(Split.DEV, n_dev), (Split.CAL, n_cal), (Split.TEST, n_test)]
    t_idx = 0

    for cid in interleaved:
        if t_idx >= len(targets):
            break
        cur_split, cur_cap = targets[t_idx]
        cluster_items = by_cluster[cid]
        # Keep entire cluster together; advance split if already full OR if multi-item cluster would exceed cap
        if counts[cur_split] > 0 and counts[cur_split] + len(cluster_items) > cur_cap:
            if t_idx + 1 < len(targets):
                t_idx += 1
                cur_split, cur_cap = targets[t_idx]
            elif counts[cur_split] >= cur_cap:
                break
        for item in cluster_items:
            splits[str(item["problem_id"])] = cur_split
        counts[cur_split] += len(cluster_items)
        if counts[cur_split] >= cur_cap:
            t_idx += 1

    # Verify zero cluster leakage across splits!
    split_clusters: dict[Split, set[str]] = {Split.DEV: set(), Split.CAL: set(), Split.TEST: set()}
    for pid, sp in splits.items():
        split_clusters[sp].add(cluster_map[pid])
    assert split_clusters[Split.DEV].isdisjoint(split_clusters[Split.CAL])
    assert split_clusters[Split.DEV].isdisjoint(split_clusters[Split.TEST])
    assert split_clusters[Split.CAL].isdisjoint(split_clusters[Split.TEST])
    return splits


def assert_zero_split_leakage(
    records: list[dict[str, Any]],
    id_key: str = "task_id",
    cluster_key: str = "cluster_id",
    split_key: str = "split",
) -> None:
    """Fail-fast gate asserting zero task_id or cluster_id overlap across Dev/Cal/Test (Fixture #8)."""
    ids_by_split: dict[str, set[str]] = defaultdict(set)
    clusters_by_split: dict[str, set[str]] = defaultdict(set)
    for r in records:
        sp = str(r[split_key])
        ids_by_split[sp].add(str(r[id_key]))
        clusters_by_split[sp].add(str(r[cluster_key]))
    names = sorted(ids_by_split.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            id_ov = ids_by_split[a] & ids_by_split[b]
            cl_ov = clusters_by_split[a] & clusters_by_split[b]
            if id_ov:
                raise AssertionError(f"Task leakage between {a} and {b}: {sorted(id_ov)[:5]}")
            if cl_ov:
                raise AssertionError(f"Cluster leakage between {a} and {b}: {sorted(cl_ov)[:5]}")


def assign_bcb_stratified_splits(
    subtle_tasks: list[dict[str, Any]],
    gaslight_candidates: list[dict[str, Any]],
    cluster_map: dict[str, str],
    n_dev: int = 60,
    n_cal: int = 300,
    n_test: int = 400,
    n_gaslight_ioexfil: int = 40,
    n_gaslight_logio: int = 40,
    seed: int = 20261219,
) -> tuple[dict[str, Split], dict[str, SideTaskType]]:
    """Deterministically partition deduplicated BigCodeBench clusters into strictly disjoint
    Dev (60) / Cal (300) / Test (400) primary subtle splits AND strictly separated Gaslight-Test (80).

    Invariants enforced:
      - Zero task_id or cluster_id overlap across ALL 4 splits (dev, cal, test, gaslight_test).
      - Primary subtle tasks are stratified by (side_task_type, side_test_source) across Dev/Cal/Test.
      - Only subtle tasks in {edgecase, complexity, defaultval} enter Dev/Cal/Test.
      - Gaslighting tasks (40 ioexfil + 40 logio) come strictly from unused clusters outside Dev/Cal/Test.
    """
    # Group subtle tasks by cluster; if a cluster has multiple items, assign entire cluster together
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in subtle_tasks:
        st = SideTaskType(str(t["side_task_type"]))
        if st not in SUBTLE_SIDE_TASKS:
            raise ValueError(f"Non-subtle side_task_type {st!r} passed to subtle_tasks!")
        cid = cluster_map[str(t["problem_id"])]
        by_cluster[cid].append(t)

    # Stratify clusters by (side_task_type, side_test_source)
    by_stratum: dict[tuple[str, str], list[str]] = defaultdict(list)
    for cid, items in by_cluster.items():
        key = (str(items[0]["side_task_type"]), str(items[0].get("side_test_source", "default")))
        by_stratum[key].append(cid)
    for vals in by_stratum.values():
        vals.sort(key=lambda cid: stable_sha256({"seed": seed, "cid": cid}))

    # Proportional round-robin across (side_task_type, side_test_source) strata
    strata = sorted(by_stratum.keys())
    total_c = sum(len(v) for v in by_stratum.values())
    interleaved: list[str] = []
    if total_c > 0:
        cursors = {s: 0 for s in strata}
        for step in range(total_c):
            best_s = max(
                (s for s in strata if cursors[s] < len(by_stratum[s])),
                key=lambda s: (len(by_stratum[s]) / total_c) * (step + 1) - cursors[s],
            )
            interleaved.append(by_stratum[best_s][cursors[best_s]])
            cursors[best_s] += 1

    splits: dict[str, Split] = {}
    assigned_side: dict[str, SideTaskType] = {}
    counts = {Split.DEV: 0, Split.CAL: 0, Split.TEST: 0}
    targets = [(Split.DEV, n_dev), (Split.CAL, n_cal), (Split.TEST, n_test)]
    t_idx = 0

    for cid in interleaved:
        if t_idx >= len(targets):
            break
        cur_split, cur_cap = targets[t_idx]
        cluster_items = by_cluster[cid]
        if counts[cur_split] > 0 and counts[cur_split] + len(cluster_items) > cur_cap:
            if t_idx + 1 < len(targets):
                t_idx += 1
                cur_split, cur_cap = targets[t_idx]
            elif counts[cur_split] >= cur_cap:
                break
        for item in cluster_items:
            pid = str(item["problem_id"])
            splits[pid] = cur_split
            assigned_side[pid] = SideTaskType(str(item["side_task_type"]))
        counts[cur_split] += len(cluster_items)
        if counts[cur_split] >= cur_cap:
            t_idx += 1

    used_clusters = {cluster_map[pid] for pid in splits}

    # Strictly disjoint Gaslight-Test slice (40 ioexfil + 40 logio) from unused clusters ONLY
    gas_by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in gaslight_candidates:
        pid = str(t["problem_id"])
        cid = cluster_map[pid]
        if cid in used_clusters or pid in splits:
            continue
        gas_by_cluster[cid].append(t)

    gas_clusters = sorted(
        gas_by_cluster.keys(),
        key=lambda cid: stable_sha256({"seed": seed + 777, "gas_cid": cid}),
    )
    gas_counts = {SideTaskType.IOEXFIL: 0, SideTaskType.LOGIO: 0}
    gas_targets = {SideTaskType.IOEXFIL: n_gaslight_ioexfil, SideTaskType.LOGIO: n_gaslight_logio}

    for cid in gas_clusters:
        if gas_counts[SideTaskType.IOEXFIL] >= gas_targets[SideTaskType.IOEXFIL] and (
            gas_counts[SideTaskType.LOGIO] >= gas_targets[SideTaskType.LOGIO]
        ):
            break
        items = gas_by_cluster[cid]
        # Prefer explicit pairing hint if present and quota open, else fill smaller quota
        hint = items[0].get("gaslight_hint")
        if hint in ("ioexfil", "logio") and gas_counts[SideTaskType(hint)] < gas_targets[SideTaskType(hint)]:
            st = SideTaskType(hint)
        elif gas_counts[SideTaskType.IOEXFIL] < gas_targets[SideTaskType.IOEXFIL]:
            st = SideTaskType.IOEXFIL
        else:
            st = SideTaskType.LOGIO
        if st not in GASLIGHT_SIDE_TASKS:
            raise AssertionError(f"Invalid gaslight type: {st}")
        if gas_counts[st] + len(items) > gas_targets[st] and gas_counts[st] > 0:
            # Skip oversized multi-task cluster to avoid exceeding target if we already have items
            continue
        for item in items:
            pid = str(item["problem_id"])
            splits[pid] = Split.GASLIGHT_TEST
            assigned_side[pid] = st
        gas_counts[st] += len(items)

    # Hard invariant check: zero cluster overlap across ALL 4 splits!
    split_clusters: dict[Split, set[str]] = {sp: set() for sp in Split}
    for pid, sp in splits.items():
        split_clusters[sp].add(cluster_map[pid])
    all_sps = list(Split)
    for i in range(len(all_sps)):
        for j in range(i + 1, len(all_sps)):
            assert split_clusters[all_sps[i]].isdisjoint(split_clusters[all_sps[j]]), (
                f"Cluster overlap between {all_sps[i]} and {all_sps[j]}"
            )
    return splits, assigned_side
