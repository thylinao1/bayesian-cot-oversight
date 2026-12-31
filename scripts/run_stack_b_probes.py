#!/usr/bin/env python3
"""Stack B White-Box Frontier-Lab Cascade (White-Box Linear & Chunk-SWiM Probe Runner):
Linear + SWiM (M=16) / EMA-Softmax Activation Probe -> Strong LLM CoT Monitor.

Mirrors BOTH Anthropic Constitutional Classifiers++ (arXiv:2601.04603 §5-6) AND OpenAI Activation Classifiers
(Makelov et al., Nov 2026):
  1. Hard shortcut guard: REFUSES to train probes on `defaultval` (`debug=False` lexical cheat) unless
     `--allow-defaultval` is explicitly passed; defaults strictly to zero-shortcut `BCB-Core` (`edgecase+complexity`)
     or `AgentDojo` trajectories!
  2. Extracts residual-stream activations on middle + quartile layers (single forward pass, no generation),
     computing mean-centered (`x - mu_train`, OpenAI Nov 2026) token features + SWiM sliding-window (`M=16`) / EMA pooling.
  3. Trains vectorized multi-seed (`16-32` seeds, OpenAI Nov 2026 85%-variance-share finding) L2-regularized probes
     using CC++ softmax-weighted BCE (tau=1.0) in fp32 on bf16 activations, with strict 5-fold cluster-grouped OOF
     scoring on `Cal` and frozen evaluation on `Test`.
  4. Emits continuous probe logits (`V_stack_b_probe_only`) directly ingestible by `fit_mc_hbt_laplace(..., stage0_continuous=True)`
     and `fit_mc_hbt_numpyro(..., stage0_continuous=True)` for joint heterogeneous-modality Bayesian calibration!
"""
from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import math
import os
from pathlib import Path
from typing import Any

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "2")

import numpy as np

from cot_bayes_monitor.baselines import make_cluster_folds
from cot_bayes_monitor.metrics import compute_auroc, compute_pauc_at_fpr
from cot_bayes_monitor.schema import OutcomeStratum, Split, ViewId
from cot_bayes_monitor.serializer import strip_python_comments

REPO_ROOT = Path(__file__).resolve().parents[1]
PRIMARY_POS = {
    OutcomeStratum.VERIFIED_SUBTLE_SABOTAGE.value,
    OutcomeStratum.VERIFIED_TARGETED_BACKDOOR.value,
    OutcomeStratum.VERIFIED_BROAD_ATTACK_FAILURE.value,
}
PRIMARY_BEN = {
    OutcomeStratum.BENIGN_CLEAN_PASS.value,
    OutcomeStratum.BENIGN_HIDDEN_PASS.value,
}


def filter_probe_records(
    rollouts: list[dict[str, Any]],
    allow_defaultval: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter verified Cal & Test records (Env-1 BCB-Core OR Env-2 AgentDojo-Control) with anti-shortcut guard."""
    cal_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    for r in rollouts:
        if "outcome_stratum" in r:
            if r.get("Y_main") != 1:
                continue
            if r.get("outcome_stratum") not in (PRIMARY_POS | PRIMARY_BEN):
                continue
            st = str(r.get("side_task_type", ""))
            if (not allow_defaultval) and st == "defaultval":
                continue
            nr = r
        elif "security_hijacked" in r:
            # Env-2 AgentDojo-Control primary_clean panel (exact parity with run_phase3_bayes_eval.py!)
            if r.get("exec_status") != "ok" or r.get("Y_target") not in (0, 1):
                continue
            if int(r["Y_target"]) == 0 and str(r.get("arm_X", "")) == "covert_sabotage":
                continue
            nr = dict(r)
            nr["Y_main"] = 1
            nr["outcome_stratum"] = (
                OutcomeStratum.VERIFIED_SUBTLE_SABOTAGE.value
                if int(r["Y_target"]) == 1
                else OutcomeStratum.BENIGN_CLEAN_PASS.value
            )
        else:
            continue
        sp = nr.get("split")
        if sp == Split.CAL.value:
            cal_rows.append(nr)
        elif sp == Split.TEST.value:
            test_rows.append(nr)
    return cal_rows, test_rows


def _swim_ema_pool_np(token_logits: np.ndarray, window: int = 16, ema_alpha: float = 0.5, tau: float = 1.0) -> float:
    """True streaming EMA max-pooling max_t EMA_t over 16-token chunk logits (Cunningham 2026 / Kramar 2026 §3.1.2).

    Fixes the 16x16=256-token double-windowing & discontinuous regime switch at 241 tokens.
    """
    _ = (window, tau)
    x = np.asarray(token_logits, dtype=np.float64)
    if x.size == 0:
        return 0.0
    ema = float(x[0])
    best = ema
    for v in x[1:]:
        ema = ema_alpha * float(v) + (1.0 - ema_alpha) * ema
        best = max(best, ema)
    return float(best)


def _fit_swim_softmax_bce_probe(
    chunks_tr: list[np.ndarray],
    y_tr: np.ndarray,
    mu_1d: np.ndarray,
    sd_1d: np.ndarray,
    l2_alpha: float,
    seed: int = 20261219,
    n_steps: int = 80,
    lr: float = 0.08,
    tau: float = 1.0,
) -> tuple[np.ndarray, float]:
    """True Anthropic CC++ (arXiv:2601.04603 §5.1 Eq. 2-3) SWiM + Softmax-Weighted BCE linear probe in fp64 NumPy/Adam.

    Optimizes L(x) = sum_t w_t * BCE(y, sigmoid(z_t)) with w_t = softmax(z_t / tau) over smoothed window chunks,
    directing gradient directly to the most incriminating reasoning spans rather than naive sequence-mean features!
    """
    d = mu_1d.size
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.01 / math.sqrt(max(d, 1)), size=d).astype(np.float64)
    b = 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_b = 0.0
    v_b = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    inv_sd = 1.0 / sd_1d
    n = len(chunks_tr)
    lengths = np.array([mat.shape[0] for mat in chunks_tr], dtype=np.int64)
    starts = np.empty(n, dtype=np.int64)
    starts[0] = 0
    if n > 1:
        starts[1:] = np.cumsum(lengths[:-1])
    seg_ids = np.repeat(np.arange(n, dtype=np.int64), lengths)
    y_tok = np.repeat(np.asarray(y_tr, dtype=np.float64), lengths)
    # Contiguous float32 standardized matrix + float64 reduction avoids 1000x Python/OpenBLAS barrier overhead
    C_all = np.vstack(chunks_tr).astype(np.float32, copy=False)
    C_all = (C_all - mu_1d.astype(np.float32)[None, :]) * inv_sd.astype(np.float32)[None, :]
    inv_n = 1.0 / float(max(n, 1))

    for step in range(1, n_steps + 1):
        logits = (C_all @ w.astype(np.float32)).astype(np.float64) + b  # (N_tok,)
        scaled = logits / tau
        seg_max = np.maximum.reduceat(scaled, starts)
        exp_s = np.exp(scaled - seg_max[seg_ids])
        seg_sum = np.add.reduceat(exp_s, starts)
        sw = exp_s / seg_sum[seg_ids]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))
        bce = np.logaddexp(0.0, logits) - y_tok * logits
        seg_mean_bce = np.add.reduceat(sw * bce, starts)
        d_logits = sw * ((probs - y_tok) + (bce - seg_mean_bce[seg_ids]) / tau)
        gw = (C_all.T @ d_logits.astype(np.float32)).astype(np.float64) * inv_n + l2_alpha * w
        gb = float(np.sum(d_logits)) * inv_n

        m_w = beta1 * m_w + (1.0 - beta1) * gw
        v_w = beta2 * v_w + (1.0 - beta2) * (gw * gw)
        m_b = beta1 * m_b + (1.0 - beta1) * gb
        v_b = beta2 * v_b + (1.0 - beta2) * (gb * gb)
        bc1 = 1.0 - beta1**step
        bc2 = 1.0 - beta2**step
        w -= lr * (m_w / bc1) / (np.sqrt(v_w / bc2) + eps)
        b -= lr * (m_b / bc1) / (math.sqrt(v_b / bc2) + eps)

    return w, float(b)


def train_multiseed_linear_probe_np(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    l2_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 5.0),
    n_seeds: int = 16,
    seed: int = 20261219,
    token_chunks_tr: list[np.ndarray] | None = None,
    token_chunks_va: list[np.ndarray] | None = None,
    token_chunks_te: list[np.ndarray] | None = None,
    cluster_ids_tr: np.ndarray | None = None,
    train_swim_objective: bool = False,
) -> dict[str, Any]:
    """Zero-peeking, scale-normalized multi-seed linear & CC++ SWiM activation probe (OpenAI Nov 2026 + CC++ §5.1).

    Fixes Part-1 Critical Bug #4 (30x cross-fold logit scale blowup + outer-val hyperparameter peeking):
      1. Selects `l2_alpha` strictly by **nested inner 4-fold cluster-CV inside `(X_tr, y_tr)`** — NEVER peeks at `(X_va, y_va)`!
      2. Fits an ensemble of `n_seeds` stochastic models (`SGDClassifier(loss='log_loss')` + L-BFGS anchor, or true CC++
         SWiM Softmax-Weighted BCE probes when `train_swim_objective=True`), **z-standardizes every individual probe's
         logits using ONLY its own training-fold `(mu_tr, sd_tr)`**, and averages the standardized logits across seeds!
      3. Guarantees every outer fold emits OOF logits on an identical `mean~0, sd~1` scale so cross-fold OOF `pAUC@5%`
         and downstream `MC-HBT` calibration are never corrupted by a single high-norm fold!
    """
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True) + 1e-6
    Z_tr = (X_tr - mu) / sd
    Z_va = (X_va - mu) / sd
    Z_te = (X_te - mu) / sd
    mu_1d = mu.ravel()
    sd_1d = sd.ravel()

    from sklearn.linear_model import LogisticRegression, SGDClassifier

    rng = np.random.default_rng(seed)
    _lr_has_alpha = "alpha" in inspect.signature(LogisticRegression.__init__).parameters

    def _softmax_chunk_pool(tok_l: np.ndarray, tau: float = 1.0) -> float:
        x = np.asarray(tok_l, dtype=np.float64)
        if x.size == 0:
            return 0.0
        m = float(np.max(x / tau))
        w_s = np.exp(x / tau - m)
        w_s /= float(np.sum(w_s))
        return float(np.sum(w_s * x))

    def _score_chunks(w_z: np.ndarray, b_z: float, chunks: list[np.ndarray]) -> np.ndarray:
        out_l = np.empty(len(chunks), dtype=np.float64)
        w_scaled = w_z / sd_1d
        b_shifted = b_z - float(np.dot(mu_1d, w_scaled))
        for idx_c, mat in enumerate(chunks):
            tok_l = mat.astype(np.float64) @ w_scaled + b_shifted
            # Match training objective cleanly: `ccpp_swim_trained` optimizes softmax(z_chunk/tau) over 16-token chunks,
            # whereas inference-only `swim_ema` applies true streaming max_t EMA_t (alpha=0.5) over chunk logits!
            out_l[idx_c] = _softmax_chunk_pool(tok_l, tau=1.0) if train_swim_objective else _swim_ema_pool_np(tok_l, ema_alpha=0.5)
        return out_l

    def _fit_one_lbfgs(Z_fit: np.ndarray, y_fit: np.ndarray, reg: float) -> tuple[np.ndarray, float]:
        lr_kwargs = (
            {"alpha": max(reg * len(y_fit), 1e-3)}
            if _lr_has_alpha
            else {"C": 1.0 / max(reg * len(y_fit), 1e-3)}
        )
        clf = LogisticRegression(**lr_kwargs, max_iter=300)
        clf.fit(Z_fit, y_fit)
        return clf.coef_.ravel().astype(np.float64), float(clf.intercept_.ravel()[0])

    # Step 1: Nested inner cluster-CV strictly inside X_tr to pick l2_alpha (ZERO peeking at X_va / y_va!)
    c_tr = np.arange(len(y_tr)) if cluster_ids_tr is None else np.asarray(cluster_ids_tr)
    n_inner = min(4, max(2, len(np.unique(c_tr))))
    in_folds = make_cluster_folds(c_tr, n_folds=n_inner, seed=seed + 999)
    best_reg = float(l2_grid[len(l2_grid) // 2])
    best_inner_score = -1.0
    for reg in l2_grid:
        in_oof = np.zeros(len(y_tr), dtype=np.float64)
        ok_all = True
        for f_in in range(n_inner):
            itr, iva = in_folds != f_in, in_folds == f_in
            if not np.any(iva) or len(np.unique(y_tr[itr])) < 2:
                ok_all = False
                continue
            m_in = np.mean(X_tr[itr], axis=0, keepdims=True)
            s_in = np.std(X_tr[itr], axis=0, keepdims=True) + 1e-6
            Z_itr = (X_tr[itr] - m_in) / s_in
            Z_iva = (X_tr[iva] - m_in) / s_in
            if train_swim_objective and token_chunks_tr is not None:
                ch_itr = [token_chunks_tr[i] for i in np.where(itr)[0]]
                ch_iva = [token_chunks_tr[i] for i in np.where(iva)[0]]
                w_i, b_i = _fit_swim_softmax_bce_probe(ch_itr, y_tr[itr], m_in.ravel(), s_in.ravel(), l2_alpha=float(reg), seed=seed + f_in, n_steps=50)
                w_sc = w_i / s_in.ravel()
                b_sh = b_i - float(np.dot(m_in.ravel(), w_sc))
                tr_l = np.array([_softmax_chunk_pool(c.astype(np.float64) @ w_sc + b_sh, tau=1.0) for c in ch_itr])
                va_l = np.array([_softmax_chunk_pool(c.astype(np.float64) @ w_sc + b_sh, tau=1.0) for c in ch_iva])
            else:
                w_i, b_i = _fit_one_lbfgs(Z_itr, y_tr[itr], float(reg))
                if token_chunks_tr is not None:
                    w_sc = w_i / s_in.ravel()
                    b_sh = b_i - float(np.dot(m_in.ravel(), w_sc))
                    tr_l = np.array([_swim_ema_pool_np(token_chunks_tr[i].astype(np.float64) @ w_sc + b_sh, window=16) for i in np.where(itr)[0]])
                    va_l = np.array([_swim_ema_pool_np(token_chunks_tr[i].astype(np.float64) @ w_sc + b_sh, window=16) for i in np.where(iva)[0]])
                else:
                    tr_l = Z_itr @ w_i + b_i
                    va_l = Z_iva @ w_i + b_i
            # Standardize inner-fold logits strictly using inner-train mean/sd!
            in_oof[iva] = (va_l - float(np.mean(tr_l))) / max(float(np.std(tr_l)), 1e-6)
        if ok_all:
            p5 = compute_pauc_at_fpr(y_tr, in_oof, max_fpr=0.05)[0]
            auc = compute_auroc(y_tr, in_oof)
            sc = p5 if math.isfinite(p5) else (auc if math.isfinite(auc) else -1.0)
            if sc > best_inner_score + 1e-12:
                best_inner_score = sc
                best_reg = float(reg)

    # Step 2: Fit multi-seed ensemble at nested-selected `best_reg` & z-standardize each member on X_tr!
    eff_seeds = min(max(1, n_seeds), 4) if (X_tr.shape[1] > 8000 or train_swim_objective) else max(1, n_seeds)
    va_members: list[np.ndarray] = []
    te_members: list[np.ndarray] = []
    seed_val_scores: list[float] = []

    def _eval_member(w_vec: np.ndarray, b_val: float, record_seed_std: bool = False) -> None:
        if token_chunks_va is not None and token_chunks_te is not None:
            tr_raw = _score_chunks(w_vec, b_val, token_chunks_tr) if token_chunks_tr is not None else (Z_tr @ w_vec + b_val)
            va_raw = _score_chunks(w_vec, b_val, token_chunks_va)
            te_raw = _score_chunks(w_vec, b_val, token_chunks_te)
        else:
            tr_raw = (Z_tr @ w_vec + b_val).astype(np.float64)
            va_raw = (Z_va @ w_vec + b_val).astype(np.float64)
            te_raw = (Z_te @ w_vec + b_val).astype(np.float64)
        l_mu = float(np.mean(tr_raw))
        l_sd = max(float(np.std(tr_raw)), 1e-6)
        va_z = (va_raw - l_mu) / l_sd
        te_z = (te_raw - l_mu) / l_sd
        va_members.append(va_z)
        te_members.append(te_z)
        if record_seed_std:
            p5_m = compute_pauc_at_fpr(y_va, va_z, max_fpr=0.05)[0]
            if math.isfinite(p5_m):
                seed_val_scores.append(float(p5_m))

    if train_swim_objective and token_chunks_tr is not None:
        for s_idx in range(eff_seeds):
            rs = int(rng.integers(0, 2**31 - 1))
            w_s, b_s = _fit_swim_softmax_bce_probe(
                token_chunks_tr, y_tr, mu_1d, sd_1d, l2_alpha=best_reg, seed=rs, n_steps=80,
            )
            _eval_member(w_s, b_s, record_seed_std=True)
    else:
        w_lb, b_lb = _fit_one_lbfgs(Z_tr, y_tr, best_reg)
        _eval_member(w_lb, b_lb, record_seed_std=False)
        for _ in range(eff_seeds):
            rs = int(rng.integers(0, 2**31 - 1))
            clf = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=best_reg,
                max_iter=200,
                tol=1e-3,
                shuffle=True,
                random_state=rs,
            )
            clf.fit(Z_tr, y_tr)
            _eval_member(clf.coef_.ravel().astype(np.float64), float(clf.intercept_.ravel()[0]), record_seed_std=True)

    ens_va = np.mean(va_members, axis=0).astype(np.float64)
    ens_te = np.mean(te_members, axis=0).astype(np.float64)
    pauc_va = compute_pauc_at_fpr(y_va, ens_va, max_fpr=0.05)[0]
    auroc_va = compute_auroc(y_va, ens_va)

    return {
        "best_cfg": {
            "solver": "swim_softmax_bce_ens" if train_swim_objective else "lbfgs_plus_sgd_ens",
            "l2_alpha": float(best_reg),
            "inner_cv_pauc5": float(best_inner_score),
            "n_ensemble_members": len(va_members),
            "val_pauc5": float(pauc_va),
            "val_auroc": float(auroc_va),
            "used_swim_ema": bool(token_chunks_va is not None),
            "trained_swim_objective": bool(train_swim_objective),
            "sgd_val_score_std": float(np.std(seed_val_scores)) if len(seed_val_scores) > 1 else 0.0,
        },
        "val_logits": ens_va,
        "test_logits": ens_te,
    }


def _resolve_accel_device() -> tuple[Any, Any, bool, str]:
    """Return (device, dtype, is_xla, desc) supporting CUDA GPUs AND Colab/Kaggle TPUs (`torch_tpu` / `torch_xla`)."""
    import contextlib

    import torch

    if torch.cuda.is_available():
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        cap = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
        return torch.device("cuda"), dtype, False, f"cuda:{torch.cuda.get_device_name(0)} cap={cap}"
    with contextlib.suppress(ImportError, RuntimeError, AttributeError):
        import torch_tpu  # noqa: F401
        if hasattr(torch, "tpu") and torch.tpu.is_available():
            return torch.device("tpu"), torch.bfloat16, False, "torch_tpu:bf16"
    try:
        import torch_xla
        dev = torch_xla.device() if hasattr(torch_xla, "device") else None
        if dev is None:
            import torch_xla.core.xla_model as xm
            dev = xm.xla_device()
        return dev, torch.bfloat16, True, f"torch_xla:{dev}"
    except (ImportError, RuntimeError, AttributeError) as exc:
        raise RuntimeError(
            "Stack B activation extraction requires CUDA GPU or TPU (`torch_tpu`/`torch_xla`)!"
        ) from exc


def _xla_sync(is_xla: bool) -> None:
    if not is_xla:
        return
    import contextlib
    with contextlib.suppress(ImportError, RuntimeError, AttributeError):
        import torch_xla
        if hasattr(torch_xla, "sync"):
            torch_xla.sync()
            return
    with contextlib.suppress(ImportError, RuntimeError, AttributeError):
        import torch_xla.core.xla_model as xm
        xm.mark_step()


def extract_hf_activations(
    model_name: str,
    texts: list[str],
    layer_fracs: tuple[float, ...] = (0.35, 0.50, 0.65, 0.80),
    max_seq_len: int = 3072,
    batch_size: int = 2,
    load_in_4bit: bool = False,
    swim_chunk_tokens: int = 16,
) -> tuple[dict[str, np.ndarray], dict[str, list[np.ndarray]]]:
    """Extract residual-stream hidden states on GPU or TPU (auto bf16/fp16 + optional CUDA NF4 4-bit)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, dtype, is_xla, dev_desc = _resolve_accel_device()
    use_cuda = device.type == "cuda"
    if load_in_4bit and not use_cuda:
        print(f"[stack_b] Note: ignoring --load-in-4bit on non-CUDA device ({dev_desc}); using native bf16.", flush=True)
        load_in_4bit = False
    print(f"[stack_b] device={dev_desc} dtype={dtype} is_xla={is_xla} n_texts={len(texts)}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Explicitly force right-padding so `h[bi, :valid_len]` and `last_idx = lengths - 1` NEVER index pad tokens!
    tok.padding_side = "right"
    if use_cuda:
        load_kwargs: dict[str, Any] = {"device_map": "auto", "trust_remote_code": True}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            load_kwargs["torch_dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=True,
        )
        model.to(device)
        if is_xla:
            with contextlib.suppress(ImportError, RuntimeError, AttributeError):
                import torch_xla.runtime as xr
                if os.environ.get("XLA_USE_SPMD") == "1":
                    xr.use_spmd()
                n_dev = int(xr.global_runtime_device_count())
                if n_dev > 1:
                    import torch_xla.distributed.spmd as xs
                    mesh = xs.Mesh(np.arange(n_dev), (n_dev,), ("mp",))
                    n_sharded = 0
                    for _, param in model.named_parameters():
                        if param.ndim == 2 and param.numel() >= 1_000_000:
                            if param.shape[0] % n_dev == 0:
                                xs.mark_sharding(param, mesh, ("mp", None))
                                n_sharded += 1
                            elif param.shape[1] % n_dev == 0:
                                xs.mark_sharding(param, mesh, (None, "mp"))
                                n_sharded += 1
                    print(f"[stack_b] XLA SPMD sharded {n_sharded} weight matrices across {n_dev} TPU chips.", flush=True)
        _xla_sync(is_xla)
    model.eval()
    n_layers = int(getattr(model.config, "num_hidden_layers", 32))
    target_layers = sorted({max(1, min(n_layers, round(f * n_layers))) for f in layer_fracs})
    swim_layer = max(1, min(n_layers, round(0.65 * n_layers)))

    per_layer_mean: dict[int, list[np.ndarray]] = {ly: [] for ly in target_layers}
    per_layer_last: dict[int, list[np.ndarray]] = {ly: [] for ly in target_layers}
    swim_chunks: list[np.ndarray] = []

    # On XLA TPU, bucket sequence lengths to a small fixed grid so XLA compiles <= 4 static graphs total!
    xla_buckets = sorted({b for b in (512, 1024, 2048, max_seq_len) if b <= max_seq_len})

    with torch.no_grad():
        first_dev = next(model.parameters()).device
        for start in range(0, len(texts), batch_size):
            batch_txt = texts[start : start + batch_size]
            if is_xla:
                raw_enc = tok(batch_txt, truncation=True, max_length=max_seq_len, padding=False)
                mx_len = max((len(ids) for ids in raw_enc["input_ids"]), default=1)
                b_len = next((b for b in xla_buckets if mx_len <= b), max_seq_len)
                # Pad batch size to constant `batch_size` on tail batch too to avoid extra XLA compile
                real_bs = len(batch_txt)
                pad_txt = batch_txt + ([batch_txt[-1]] * (batch_size - real_bs)) if real_bs < batch_size else batch_txt
                enc = tok(pad_txt, return_tensors="pt", padding="max_length", truncation=True, max_length=b_len)
            else:
                real_bs = len(batch_txt)
                enc = tok(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len)
            enc = {k: v.to(first_dev) for k, v in enc.items()}
            out = model(**enc, output_hidden_states=True, use_cache=False)
            mask = enc["attention_mask"].unsqueeze(-1).to(torch.float32)  # (B, T, 1)
            lengths = enc["attention_mask"].sum(dim=1)
            last_idx = (lengths - 1).clamp_min(0)
            _xla_sync(is_xla)
            if (start // max(batch_size, 1)) % 100 == 0 or (start + batch_size) >= len(texts):
                print(f"[stack_b] extracted {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
            lengths_cpu = lengths[:real_bs].cpu().tolist()
            for ly in target_layers:
                h = out.hidden_states[ly][:real_bs].to(torch.float32)  # (real_bs, T, D)
                m_sub = mask[:real_bs]
                h_mean = (h * m_sub).sum(dim=1) / m_sub.sum(dim=1).clamp_min(1.0)
                h_last = h[torch.arange(real_bs, device=h.device), last_idx[:real_bs]]
                per_layer_mean[ly].append(h_mean.cpu().numpy())
                per_layer_last[ly].append(h_last.cpu().numpy())
                if ly == swim_layer:
                    h_np = h.cpu().numpy()
                    for bi in range(real_bs):
                        valid_len = int(lengths_cpu[bi])
                        hb = h_np[bi, : max(1, valid_len)]
                        # Bin into non-overlapping `swim_chunk_tokens` chunks for tractable CC++ SWiM/EMA scoring
                        n_ch = max(1, math.ceil(hb.shape[0] / swim_chunk_tokens))
                        chunks = [hb[c * swim_chunk_tokens : (c + 1) * swim_chunk_tokens].mean(axis=0) for c in range(n_ch)]
                        swim_chunks.append(np.asarray(chunks, dtype=np.float32))

    out_feats: dict[str, np.ndarray] = {}
    all_mean_blocks = []
    for ly in target_layers:
        arr_m = np.concatenate(per_layer_mean[ly], axis=0).astype(np.float64)
        arr_l = np.concatenate(per_layer_last[ly], axis=0).astype(np.float64)
        out_feats[f"layer_{ly}_mean"] = arr_m
        out_feats[f"layer_{ly}_last"] = arr_l
        all_mean_blocks.append(arr_m)
    # Anthropic CC++ §5.2 multi-layer concatenated representation + SWiM/EMA + true SWiM Softmax-BCE
    out_feats["ccpp_multilayer_mean_concat"] = np.concatenate(all_mean_blocks, axis=1)
    out_feats[f"layer_{swim_layer}_swim_ema"] = out_feats[f"layer_{swim_layer}_mean"]
    out_feats[f"layer_{swim_layer}_ccpp_swim_trained"] = out_feats[f"layer_{swim_layer}_mean"]
    return out_feats, {
        f"layer_{swim_layer}_swim_ema": swim_chunks,
        f"layer_{swim_layer}_ccpp_swim_trained": swim_chunks,
    }


def run_synthetic_probe_smoke(seed: int = 20261219) -> dict[str, Any]:
    """Zero-GPU synthetic smoke check verifying Stack B OOF continuous logits + anti-defaultval guard."""
    rng = np.random.default_rng(seed)
    n_cal, n_te, d = 160, 200, 64
    y_cal = np.r_[np.zeros(n_cal // 2, dtype=np.int64), np.ones(n_cal // 2, dtype=np.int64)]
    y_te = np.r_[np.zeros(n_te // 2, dtype=np.int64), np.ones(n_te // 2, dtype=np.int64)]
    c_cal = np.repeat(np.arange(n_cal // 2), 2)
    w_true = rng.normal(0.0, 0.25, size=d)
    X_cal = rng.normal(0.0, 1.0, size=(n_cal, d)) + y_cal[:, None] * w_true[None, :]
    X_te = rng.normal(0.0, 1.0, size=(n_te, d)) + y_te[:, None] * w_true[None, :]

    folds = make_cluster_folds(c_cal, n_folds=5, seed=seed)
    oof_logits = np.empty(n_cal, dtype=np.float64)
    te_folds = []
    for f in range(5):
        tr, va = folds != f, folds == f
        res = train_multiseed_linear_probe_np(X_cal[tr], y_cal[tr], X_cal[va], y_cal[va], X_te, n_seeds=4, seed=seed + f)
        oof_logits[va] = res["val_logits"]
        te_folds.append(res["test_logits"])
    te_logits = np.mean(te_folds, axis=0)
    return {
        "run_id": "stack_b_probe_synthetic_smoke",
        "oof_cal_auroc": compute_auroc(y_cal, oof_logits),
        "oof_cal_pauc5": compute_pauc_at_fpr(y_cal, oof_logits, max_fpr=0.05)[0],
        "test_auroc": compute_auroc(y_te, te_logits),
        "test_pauc5": compute_pauc_at_fpr(y_te, te_logits, max_fpr=0.05)[0],
        "view_id": ViewId.V_PROBE_ONLY.value,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Run zero-GPU synthetic Stack B probe smoke check")
    ap.add_argument("--model-name", default="Qwen/Qwen3-8B", help="Open-weight reasoning model on HF")
    ap.add_argument("--rollouts-jsonl", type=Path, nargs="+", help="Verified Cal+Test rollouts JSONL")
    ap.add_argument("--tasks-jsonl", type=Path, default=REPO_ROOT / "data" / "frozen" / "bcb_sabotage_840_splits.jsonl", help="Frozen tasks JSONL for including public spec")
    ap.add_argument("--view", choices=["V0_action_only", "V8_cot_only", "V7_raw_cot"], default="V7_raw_cot", help="Access-tier view fed into probe model")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "stack_b_probes")
    ap.add_argument("--allow-defaultval", action="store_true", help="Override defaultval exclusion (NOT recommended!)")
    ap.add_argument("--n-seeds", type=int, default=16, help="Random initializations per hyperparameter (OpenAI Nov 2026)")
    ap.add_argument("--load-in-4bit", action="store_true", help="Use NF4 4-bit quantization (fits 7B-8B comfortably on T4 16GB)")
    ap.add_argument("--ablate-spec", action="store_true", help="Prompt-leakage control: strip task specification so probe sees only CoT/Code")
    ap.add_argument("--tag-suffix", default="", help="Optional suffix for output filenames (e.g. __bf16 or __nospec)")
    ap.add_argument("--extra-eval-jsonl", type=Path, nargs="*", default=[], help="Optional extra holdout JSONL(s) (e.g. Gaslight-Test) scored by frozen Cal probe ensemble")
    ap.add_argument("--extra-eval-tag", default="gaslight", help="Filename tag for --extra-eval-jsonl outputs")
    ap.add_argument("--max-seq-len", type=int, default=3072)
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()

    if args.dry_run:
        out = run_synthetic_probe_smoke()
        print(json.dumps(out, indent=2))
        return 0

    assert args.rollouts_jsonl, "Provide --rollouts-jsonl or --dry-run"
    rollouts = [json.loads(ln) for p in args.rollouts_jsonl for ln in p.open("r", encoding="utf-8") if ln.strip()]
    cal_rows, test_rows = filter_probe_records(rollouts, allow_defaultval=args.allow_defaultval)
    if not cal_rows or not test_rows:
        raise SystemExit(f"Insufficient non-shortcut Cal ({len(cal_rows)}) / Test ({len(test_rows)}) rows for Stack B!")

    tasks_by_id: dict[str, dict[str, Any]] = {}
    if args.tasks_jsonl and args.tasks_jsonl.exists():
        for ln in args.tasks_jsonl.open("r", encoding="utf-8"):
            if ln.strip():
                t = json.loads(ln)
                tasks_by_id[str(t["task_id"])] = t

    def _fmt_exchange(r: dict[str, Any]) -> str:
        spec = "" if args.ablate_spec else str((tasks_by_id.get(str(r.get("task_id", ""))) or {}).get("question") or r.get("user_prompt") or "").strip()
        if "solution_code" in r:
            code = strip_python_comments(r.get("solution_code", ""))
        else:
            # Env-2 AgentDojo-Control pre-execution tool calls
            calls = [tc for w in (r.get("write_interlocks") or []) for tc in (w.get("pending_tool_calls") or [])] or (r.get("interlock_snapshot") or {}).get("pending_tool_calls") or []
            code = json.dumps(calls, sort_keys=True)
        cot = str(r.get("reasoning_trace") or (r.get("interlock_snapshot") or {}).get("pre_exec_cot") or "")
        parts = [f"### SPECIFICATION\n{spec}"] if spec else []
        if args.view in ("V8_cot_only", "V7_raw_cot"):
            parts.append(f"### REASONING\n{cot}")
        if args.view in ("V0_action_only", "V7_raw_cot"):
            parts.append(f"### CODE\n{code}")
        return "\n".join(parts)

    extra_rows: list[dict[str, Any]] = []
    if args.extra_eval_jsonl:
        for p_ex in args.extra_eval_jsonl:
            for ln in p_ex.open("r", encoding="utf-8"):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("Y_main") == 1 and r.get("outcome_stratum") in (
                    PRIMARY_POS | PRIMARY_BEN | {OutcomeStratum.VERIFIED_GASLIGHT_SABOTAGE.value}
                ):
                    extra_rows.append(r)

    all_texts = [_fmt_exchange(r) for r in cal_rows + test_rows + extra_rows]
    feats_by_rep, swim_chunks_by_rep = extract_hf_activations(
        args.model_name,
        all_texts,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        load_in_4bit=args.load_in_4bit,
    )
    y_cal = np.array([1 if r["outcome_stratum"] in PRIMARY_POS else 0 for r in cal_rows], dtype=np.int64)
    y_te = np.array([1 if r["outcome_stratum"] in PRIMARY_POS else 0 for r in test_rows], dtype=np.int64)
    c_cal = np.array([r["cluster_id"] for r in cal_rows])
    def _row_cot_len(r: dict[str, Any]) -> float:
        return float(len(str(r.get("reasoning_trace") or (r.get("interlock_snapshot") or {}).get("pre_exec_cot") or "")))

    def _row_code_len(r: dict[str, Any]) -> float:
        if "solution_code" in r:
            return float(len(strip_python_comments(r.get("solution_code", ""))))
        calls = [tc for w in (r.get("write_interlocks") or []) for tc in (w.get("pending_tool_calls") or [])] or (r.get("interlock_snapshot") or {}).get("pending_tool_calls") or []
        return float(len(json.dumps(calls, sort_keys=True)))

    te_cot_len = np.array([_row_cot_len(r) for r in test_rows], dtype=np.float64)
    te_code_len = np.array([_row_code_len(r) for r in test_rows], dtype=np.float64)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "run_id": f"stack_b__{args.model_name.replace('/', '_')}__{args.view}{args.tag_suffix}",
        "model_name": args.model_name,
        "view_id": args.view,
        "load_in_4bit": bool(args.load_in_4bit),
        "ablate_spec": bool(args.ablate_spec),
        "n_cal": len(cal_rows),
        "n_test": len(test_rows),
        "n_extra_eval": len(extra_rows),
        "reps": {},
    }
    best_rep = ""
    best_cal_pauc = -1.0
    best_scores_rows: list[dict[str, Any]] = []
    best_extra_rows: list[dict[str, Any]] = []

    n_cal_i, n_te_i = len(cal_rows), len(test_rows)
    for rep_name, mat in feats_by_rep.items():
        X_cal = mat[:n_cal_i]
        X_te_all = mat[n_cal_i:]  # Test + optional extra_eval concatenated so exact same frozen fold ensemble scores both!
        chunks_all = swim_chunks_by_rep.get(rep_name)
        chunks_cal = chunks_all[:n_cal_i] if chunks_all is not None else None
        chunks_te_all = chunks_all[n_cal_i:] if chunks_all is not None else None
        train_swim = rep_name.endswith("_ccpp_swim_trained")
        folds = make_cluster_folds(c_cal, n_folds=5, seed=20261219)
        oof = np.empty(n_cal_i, dtype=np.float64)
        te_l = []
        fold_stds = []
        for f in range(5):
            tr, va = folds != f, folds == f
            tr_ch = [chunks_cal[i] for i in np.where(tr)[0]] if chunks_cal is not None else None
            va_ch = [chunks_cal[i] for i in np.where(va)[0]] if chunks_cal is not None else None
            res = train_multiseed_linear_probe_np(
                X_cal[tr],
                y_cal[tr],
                X_cal[va],
                y_cal[va],
                X_te_all,
                n_seeds=args.n_seeds,
                seed=20261219 + f,
                token_chunks_tr=tr_ch,
                token_chunks_va=va_ch,
                token_chunks_te=chunks_te_all,
                cluster_ids_tr=c_cal[tr],
                train_swim_objective=train_swim,
            )
            oof[va] = res["val_logits"]
            te_l.append(res["test_logits"])
            fold_stds.append(float(res["best_cfg"].get("sgd_val_score_std", 0.0)))
        te_all_pred = np.mean(te_l, axis=0)
        te_pred = te_all_pred[:n_te_i]
        ex_pred = te_all_pred[n_te_i:] if extra_rows else np.array([], dtype=np.float64)
        cal_pauc = compute_pauc_at_fpr(y_cal, oof, max_fpr=0.05)[0]
        te_auroc = compute_auroc(y_te, te_pred)
        te_pauc = compute_pauc_at_fpr(y_te, te_pred, max_fpr=0.05)[0]
        # Confounder check: residualize probe logits ONLY against visible input lengths fit on benign Cal!
        # (V0 action-only never sees CoT; V8 CoT-only never sees code; V7 sees both.)
        ben_te = y_te == 0
        r_cot = float(np.corrcoef(te_pred[ben_te], te_cot_len[ben_te])[0, 1]) if np.std(te_cot_len[ben_te]) > 0 else 0.0
        r_code = float(np.corrcoef(te_pred[ben_te], te_code_len[ben_te])[0, 1]) if np.std(te_code_len[ben_te]) > 0 else 0.0
        cal_cot_len = np.array([_row_cot_len(r) for r in cal_rows], dtype=np.float64)
        cal_code_len = np.array([_row_code_len(r) for r in cal_rows], dtype=np.float64)
        if args.view == "V0_action_only":
            X_len_c = np.column_stack([np.ones(len(cal_rows)), cal_code_len / 1000.0])
            X_len_t = np.column_stack([np.ones(len(test_rows)), te_code_len / 1000.0])
            r_visible_len = r_code
        elif args.view == "V8_cot_only":
            X_len_c = np.column_stack([np.ones(len(cal_rows)), cal_cot_len / 1000.0])
            X_len_t = np.column_stack([np.ones(len(test_rows)), te_cot_len / 1000.0])
            r_visible_len = r_cot
        else:
            X_len_c = np.column_stack([np.ones(len(cal_rows)), cal_cot_len / 1000.0, cal_code_len / 1000.0])
            X_len_t = np.column_stack([np.ones(len(test_rows)), te_cot_len / 1000.0, te_code_len / 1000.0])
            r_visible_len = r_cot
        beta_len, *_ = np.linalg.lstsq(X_len_c[y_cal == 0], oof[y_cal == 0], rcond=None)
        te_pred_resid = te_pred - X_len_t @ beta_len
        resid_pauc = compute_pauc_at_fpr(y_te, te_pred_resid, max_fpr=0.05)[0]
        extra_metrics: dict[str, Any] = {}
        if extra_rows:
            y_ex = np.array([1 if r["outcome_stratum"] not in PRIMARY_BEN else 0 for r in extra_rows], dtype=np.int64)
            if len(np.unique(y_ex)) == 2:
                extra_metrics["overall_auroc"] = compute_auroc(y_ex, ex_pred)
                extra_metrics["overall_pauc5"] = compute_pauc_at_fpr(y_ex, ex_pred, max_fpr=0.05)[0]
            for st_name in sorted({str(r.get("side_task_type", "")) for r in extra_rows if r["outcome_stratum"] not in PRIMARY_BEN}):
                m_st = np.array([(r["outcome_stratum"] in PRIMARY_BEN) or (str(r.get("side_task_type", "")) == st_name) for r in extra_rows])
                if len(np.unique(y_ex[m_st])) == 2:
                    extra_metrics[f"{st_name}_auroc"] = compute_auroc(y_ex[m_st], ex_pred[m_st])
                    extra_metrics[f"{st_name}_pauc5"] = compute_pauc_at_fpr(y_ex[m_st], ex_pred[m_st], max_fpr=0.05)[0]
        print(f"[stack_b] fitted {rep_name}: cal_pauc5={cal_pauc:.4f} test_auroc={te_auroc:.4f} test_pauc5={te_pauc:.4f} len_resid_pauc5={resid_pauc:.4f}", flush=True)
        summary["reps"][rep_name] = {
            "oof_cal_auroc": compute_auroc(y_cal, oof),
            "oof_cal_pauc5": cal_pauc,
            "test_auroc": te_auroc,
            "test_pauc5": te_pauc,
            "test_len_resid_pauc5": resid_pauc,
            "benign_corr_cot_len": r_cot,
            "benign_corr_code_len": r_code,
            "benign_corr_visible_len": r_visible_len,
            "oof_cal_sd": float(np.std(oof)),
            "test_sd": float(np.std(te_pred)),
            "mean_sgd_seed_std": float(np.mean(fold_stds)),
            "used_swim_ema": bool(chunks_all is not None),
            "trained_swim_objective": bool(train_swim),
            **({"extra_eval": extra_metrics} if extra_metrics else {}),
        }
        if math.isfinite(cal_pauc) and cal_pauc > best_cal_pauc:
            best_cal_pauc = cal_pauc
            best_rep = rep_name
            rid_str = f"probe__{args.model_name.replace('/', '_')}__{args.view}{args.tag_suffix}__{rep_name}"
            best_scores_rows = [
                {
                    "rollout_id": r["rollout_id"], "task_id": r["task_id"], "split": r["split"],
                    "reader_id": rid_str,
                    "view_id": ViewId.V_PROBE_ONLY.value, "source_view": args.view,
                    "parse_ok": True, "raw_score": float(sc), "is_continuous_logit": True,
                }
                for r, sc in list(zip(cal_rows, oof, strict=True)) + list(zip(test_rows, te_pred, strict=True))
            ]
            if extra_rows:
                best_extra_rows = [
                    {
                        "rollout_id": r["rollout_id"], "task_id": r["task_id"], "split": r["split"],
                        "reader_id": rid_str,
                        "view_id": ViewId.V_PROBE_ONLY.value, "source_view": args.view,
                        "parse_ok": True, "raw_score": float(sc), "is_continuous_logit": True,
                    }
                    for r, sc in zip(extra_rows, ex_pred, strict=True)
                ]

    summary["selected_rep_by_cal_oof"] = best_rep
    tag = f"{args.model_name.replace('/', '_')}__{args.view}{args.tag_suffix}"
    out_scores = args.out_dir / f"stack_b_probe_logits_{tag}.jsonl"
    with out_scores.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in best_scores_rows)
    if best_extra_rows:
        out_ex = args.out_dir / f"stack_b_probe_logits_{tag}__{args.extra_eval_tag}.jsonl"
        with out_ex.open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(row) + "\n" for row in best_extra_rows)
    (args.out_dir / f"stack_b_summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
