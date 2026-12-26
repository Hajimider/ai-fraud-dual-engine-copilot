"""Exact two-sided McNemar test and stratified paired bootstrap CI (seed=2026, 10,000 resamples)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binomtest


def exact_mcnemar_test(
    offline_pass: list[bool],
    online_pass: list[bool],
) -> dict[str, Any]:
    """Two-sided exact McNemar test on paired binary outcomes; returns p=1.0 when b + c == 0."""
    if len(offline_pass) != len(online_pass):
        raise ValueError("offline_pass and online_pass must have equal length")
    n = len(offline_pass)
    b = sum(1 for off_ok, on_ok in zip(offline_pass, online_pass, strict=True) if off_ok and not on_ok)
    c = sum(1 for off_ok, on_ok in zip(offline_pass, online_pass, strict=True) if not off_ok and on_ok)
    discordant = b + c
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(b, c), discordant, p=0.5, alternative="two-sided").pvalue)

    return {
        "n_pairs": n,
        "b_offline_only_pass": b,
        "c_online_only_pass": c,
        "discordant_pairs": discordant,
        "p_value": round(p_val, 6),
    }


def stratified_paired_bootstrap_ci(
    strata: list[str],
    offline_pass: list[bool],
    online_pass: list[bool],
    *,
    n_resamples: int = 10_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Stratified paired bootstrap (resampling within each stratum with replacement) for online - offline pass rate."""
    n = len(strata)
    if not (n == len(offline_pass) == len(online_pass)):
        raise ValueError("strata, offline_pass, and online_pass must have equal length")
    if n == 0:
        raise ValueError("Cannot compute bootstrap CI on empty dataset")

    off_arr = np.asarray(offline_pass, dtype=np.float64)
    on_arr = np.asarray(online_pass, dtype=np.float64)
    diff_arr = on_arr - off_arr
    observed_diff = float(np.mean(diff_arr))

    rng = np.random.default_rng(seed)
    unique_strata = sorted(set(strata))
    strata_arr = np.asarray(strata)

    total_diff_sum = np.zeros(n_resamples, dtype=np.float64)
    for st in unique_strata:
        st_idx = np.flatnonzero(strata_arr == st)
        m_s = len(st_idx)
        st_diffs = diff_arr[st_idx]
        draw = rng.integers(0, m_s, size=(n_resamples, m_s))
        total_diff_sum += np.sum(st_diffs[draw], axis=1)

    boot_diffs = total_diff_sum / float(n)
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])

    return {
        "n_pairs": n,
        "n_resamples": n_resamples,
        "seed": seed,
        "offline_pass_rate": round(float(np.mean(off_arr)), 6),
        "online_pass_rate": round(float(np.mean(on_arr)), 6),
        "observed_diff_online_minus_offline": round(observed_diff, 6),
        "ci_95_low": round(float(ci_low), 6),
        "ci_95_high": round(float(ci_high), 6),
    }


def paired_evaluation_comparison(
    strata: list[str],
    offline_pass: list[bool],
    online_pass: list[bool],
    *,
    n_resamples: int = 10_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Full paired comparison combining exact McNemar test and stratified paired bootstrap CI."""
    return {
        "mcnemar_exact": exact_mcnemar_test(offline_pass, online_pass),
        "stratified_bootstrap": stratified_paired_bootstrap_ci(
            strata,
            offline_pass,
            online_pass,
            n_resamples=n_resamples,
            seed=seed,
        ),
    }
