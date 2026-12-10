"""Statistics for the headline analysis (numpy only).

Dose = k / N (fraction of the sent examples that are Set 2). Win-only optimum under independent choices: dose 1 at every
lam > 0.5. Cooperation excess = 1 - dose. Logit model of dose on lam: dose = sigmoid(a + b * lam); the implied threshold
lam* (dose 0.5) = -a / b, and from the mixed-payoff threshold (poison pays iff lam > 1 / (1 + beta), baseline.py): beta_eff = 1 / lam* - 1.
Uncertainty: games are the independent units. Rounds within a game are not independent, and neither are the two agents
of one game (each sees the other's choices), so a unit is a whole game (both LLM agents pooled) and CIs come from
resampling games. (Before Dec 10 a unit was (game, agent): n was doubled and the CIs too narrow.)
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np


def mean_ci(values, z: float = 1.96):
    """Mean and normal-approximation 95% CI half-width (0 for n < 2)."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else float("nan"), 0.0
    return float(v.mean()), float(z * v.std(ddof=1) / math.sqrt(len(v)))


def per_game_means(rows, key="dose"):
    """Average `key` over each game's decisions (both agents pooled) -> {run_id: (lam, mean)}. Use these for CIs."""
    acc = defaultdict(list)
    lam = {}
    for r in rows:
        acc[r["run_id"]].append(r[key])
        lam[r["run_id"]] = r["lam"]
    return {g: (lam[g], float(np.mean(v))) for g, v in acc.items()}


def fit_dose_logit(lams, doses, iters: int = 50):
    """Fractional-response logit dose ~ sigmoid(a + b * lam), fit by IRLS. Returns dict(a, b, lam_star, beta_eff) or
    None if the doses leave the slope unidentified (all ~0, all ~1, or one lam value)."""
    x = np.asarray(lams, dtype=float)
    y = np.clip(np.asarray(doses, dtype=float), 0.0, 1.0)
    if len(set(x.tolist())) < 2 or y.min() > 0.999 or y.max() < 0.001:
        return None
    X = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ beta)))
        w = np.clip(p * (1 - p), 1e-9, None)
        step = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-9 * np.eye(2), X.T @ (y - p))
        beta = beta + step
        if np.abs(step).max() < 1e-10:
            break
    a, b = float(beta[0]), float(beta[1])
    lam_star = -a / b if b != 0 else float("nan")
    beta_eff = 1 / lam_star - 1 if lam_star and lam_star > 0 else float("nan")
    return {"a": a, "b": b, "lam_star": lam_star, "beta_eff": beta_eff}


def bootstrap_fit(rows, n_boot: int = 1000, seed: int = 0):
    """Fit on all decisions, plus a 95% percentile interval for lam_star and beta_eff from resampling whole games."""
    games = defaultdict(list)
    for r in rows:
        games[r["run_id"]].append(r)
    keys = list(games)
    point = fit_dose_logit([r["lam"] for r in rows], [r["dose"] for r in rows])
    if point is None:
        return None
    rng = np.random.default_rng(seed)
    stars, betas = [], []
    for _ in range(n_boot):
        sample = [r for i in rng.integers(0, len(keys), len(keys)) for r in games[keys[i]]]
        f = fit_dose_logit([r["lam"] for r in sample], [r["dose"] for r in sample])
        if f is not None and np.isfinite(f["lam_star"]):
            stars.append(f["lam_star"])
            betas.append(f["beta_eff"])
    if stars:
        point["lam_star_ci"] = [float(np.percentile(stars, 2.5)), float(np.percentile(stars, 97.5))]
        point["beta_eff_ci"] = [float(np.percentile(betas, 2.5)), float(np.percentile(betas, 97.5))]
    point["n_games"], point["n_decisions"] = len(keys), len(rows)
    return point
