"""Bias-adjusted link from Combine cut metrics to in-game separation.

The naive question, "do receivers with better Combine cuts separate more?",
is confounded twice:

1. Draft capital. Teams draft good movers early, and early picks get more
   snaps, better quarterbacks and friendlier usage. Controls: log overall
   pick, an undrafted flag, and the stopwatch numbers scouts already had.
2. Who shows up in the sample. Only players who earn routes have outcomes.
   Inverse-probability weights rebalance the analysis sample toward the
   whole drafted cohort, so conclusions are not just about players who
   already stuck.

The model is weighted least squares on route-level rows with standard
errors clustered by player (each player contributes many correlated
routes), plus a player-cluster bootstrap for the headline effect.
Everything is plain numpy/scikit-learn so it runs the same on Kaggle.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

UDFA_PICK = 260  # one past the last pick, for undrafted players


def draft_capital(players: pd.DataFrame) -> pd.DataFrame:
    p = players[["nfl_id", "draft_overall_pick"]].copy()
    p["undrafted"] = p["draft_overall_pick"].isna().astype(int)
    p["log_pick"] = np.log(p["draft_overall_pick"].fillna(UDFA_PICK).clip(lower=1))
    return p[["nfl_id", "log_pick", "undrafted"]]


def selection_weights(
    cohort: pd.DataFrame,
    in_sample: pd.Series,
    predictors: list[str],
    trim_quantile: float = 0.99,
) -> pd.Series:
    """Stabilized inverse-probability-of-selection weights, one per player.

    cohort: one row per player in the position group (drafted or signed),
    in_sample: boolean per row, True if the player has enough routes to
    enter the outcome model.
    """
    X = cohort[predictors].astype(float)
    X = X.fillna(X.median())
    y = in_sample.astype(int).to_numpy()
    clf = LogisticRegression(max_iter=1000).fit((X - X.mean()) / X.std(ddof=0).replace(0, 1), y)
    p = clf.predict_proba((X - X.mean()) / X.std(ddof=0).replace(0, 1))[:, 1]
    w = y.mean() / np.clip(p, 1e-3, None)
    w = np.minimum(w, np.quantile(w[y == 1], trim_quantile))
    return pd.Series(np.where(y == 1, w, np.nan), index=cohort.index, name="ipw")


@dataclass
class Fit:
    coef: pd.Series
    se: pd.Series
    n_obs: int
    n_clusters: int

    @property
    def table(self) -> pd.DataFrame:
        t = pd.DataFrame({"coef": self.coef, "se": self.se})
        t["z"] = t["coef"] / t["se"]
        t["ci_low"] = t["coef"] - 1.96 * t["se"]
        t["ci_high"] = t["coef"] + 1.96 * t["se"]
        return t


def design_matrix(df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    X = df[numeric].astype(float).copy()
    for c in categorical:
        X = X.join(pd.get_dummies(df[c].astype("category"), prefix=c, drop_first=True, dtype=float))
    X.insert(0, "const", 1.0)
    return X


def wls_cluster(y: np.ndarray, X: pd.DataFrame, weights: np.ndarray, groups: np.ndarray) -> Fit:
    """Weighted least squares with CR1 cluster-robust standard errors."""
    Xv = X.to_numpy(float)
    w = np.asarray(weights, float)
    sw = np.sqrt(w)
    Xw, yw = Xv * sw[:, None], np.asarray(y, float) * sw
    bread = np.linalg.pinv(Xw.T @ Xw)
    beta = bread @ Xw.T @ yw
    resid = yw - Xw @ beta
    meat = np.zeros((Xv.shape[1], Xv.shape[1]))
    uniq = pd.unique(groups)
    for g in uniq:
        idx = groups == g
        s = Xw[idx].T @ resid[idx]
        meat += np.outer(s, s)
    n, k, G = len(yw), Xv.shape[1], len(uniq)
    adj = (G / (G - 1)) * ((n - 1) / (n - k)) if G > 1 and n > k else 1.0
    V = adj * bread @ meat @ bread
    return Fit(pd.Series(beta, index=X.columns), pd.Series(np.sqrt(np.diag(V)), index=X.columns), n, G)


def fit_separation(
    routes: pd.DataFrame,
    feature: str,
    controls: list[str],
    categorical: list[str],
    weight_col: str | None = "ipw",
    outcome: str = "separation",
) -> Fit:
    """outcome ~ standardized feature + controls, clustered by player."""
    cols = [outcome, feature] + controls + categorical + ["nfl_id"] + ([weight_col] if weight_col else [])
    d = routes.dropna(subset=[c for c in cols if c in routes.columns]).copy()
    d[feature] = (d[feature] - d[feature].mean()) / d[feature].std(ddof=0)
    X = design_matrix(d, [feature] + controls, categorical)
    w = d[weight_col].to_numpy() if weight_col else np.ones(len(d))
    return wls_cluster(d[outcome].to_numpy(), X, w, d["nfl_id"].to_numpy())


def cluster_bootstrap(routes: pd.DataFrame, fit_fn, term: str, n_boot: int = 500, seed: int = 0) -> np.ndarray:
    """Resample whole players with replacement; return the term's estimates."""
    rng = np.random.default_rng(seed)
    ids = routes["nfl_id"].unique()
    groups = {i: g for i, g in routes.groupby("nfl_id")}
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        parts = []
        for j, pid in enumerate(pick):
            g = groups[pid].copy()
            g["nfl_id"] = j  # a player drawn twice counts as two clusters
            parts.append(g)
        try:
            draws.append(fit_fn(pd.concat(parts, ignore_index=True)).coef[term])
        except (np.linalg.LinAlgError, KeyError, ValueError):
            continue
    return np.asarray(draws)


def shrunk_player_effects(routes: pd.DataFrame, resid_col: str = "resid") -> pd.DataFrame:
    """Empirical-Bayes player effects: each player's mean residual separation,
    shrunk toward zero by how many routes back it up."""
    g = routes.groupby("nfl_id")[resid_col].agg(["mean", "var", "count"])
    within = g["var"].fillna(g["var"].median()).median()
    between = max(g["mean"].var() - within / g["count"].mean(), 1e-6)
    g["shrink"] = between / (between + within / g["count"])
    g["effect"] = g["shrink"] * g["mean"]
    return g.rename(columns={"count": "routes"}).reset_index()[["nfl_id", "routes", "effect", "shrink"]]
