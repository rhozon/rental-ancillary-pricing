"""Section 5.4: from the sample to the universe.

Four questions. How wide is the uncertainty once offers that share a store or a week are allowed
to look alike (cluster bootstrap)? What would the estimate be for a universe with a different mix
of stores (raking, post-stratification, multilevel regression with post-stratification)? What
happens at prices never tested (extrapolation with and without an economic form)? And how often
do the intervals cover the truth when the whole world is drawn again (coverage)?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier

from anc import estimands as E
from anc import identify as I
from anc import thin


# --- bootstrap -------------------------------------------------------------------------------

def _stats(df, y, x, cluster, weight=None):
    w = np.ones(len(df)) if weight is None else np.asarray(weight, float)
    yy = df[y].to_numpy(float)
    xx = np.zeros(len(df)) if x is None else df[x].to_numpy(float)
    g = pd.factorize(df[cluster])[0] if not isinstance(cluster, np.ndarray) else pd.factorize(cluster)[0]
    K = g.max() + 1
    cols = [w, w * yy, w * xx, w * xx * yy, w * xx * xx]
    return np.column_stack([np.bincount(g, c, K) for c in cols])


def _estimate(S, slope):
    n, sy, sx, sxy, sxx = S.T if S.ndim == 2 else S
    my = sy / n
    if not slope:
        return my
    mx = sx / n
    b = (sxy - n * mx * my) / (sxx - n * mx * mx)
    return b / my


def boot(df, y, x=None, cluster="row", b=200, seed=0, weight=None):
    """Mean of y (x None) or LPM slope of y on x over mean y, with clusters resampled whole.

    cluster names a column; "row" resamples offers one by one.
    """
    d = df if cluster != "row" or "row" in df else df.assign(row=np.arange(len(df)))
    S = _stats(d, y, x, cluster, weight)
    est = float(_estimate(S.sum(0), x is not None))
    rng = np.random.default_rng(seed)
    K = len(S)
    reps = np.array([_estimate(rng.multinomial(K, np.full(K, 1 / K)) @ S, x is not None) for _ in range(b)])
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"est": est, "se": float(reps.std(ddof=1)), "lo": float(lo), "hi": float(hi), "clusters": K}


# --- reweighting -----------------------------------------------------------------------------

def rake(df, margins, iters=200, tol=1e-10):
    """Iterative proportional fitting: weights whose shares match every margin."""
    w = np.ones(len(df))
    for _ in range(iters):
        worst = 0.0
        for col, target in margins.items():
            v = df[col].to_numpy()
            tot = w.sum()
            for k, share in target.items():
                m = v == k
                cur = w[m].sum() / tot
                if cur > 0:
                    w[m] *= share / cur
                    worst = max(worst, abs(cur - share))
        if worst < tol:
            break
    return w * len(df) / w.sum()


def _ab(offers, addon):
    b = I._booked(offers, "ab")
    b["lf"] = np.log(b[f"factor_{addon}"])
    b["y"] = b[f"take_{addon}"].astype(float)
    b["proxy"] = np.where(b["corporate_code"] | (b["lead_days"] <= 7), "short_or_corp", "long")
    return b


def universe_truth(sessions, truth, addon, shares, mask=None):
    """True elasticity for a universe whose offers split by store kind as in `shares`."""
    s = sessions if mask is None else sessions.loc[np.asarray(mask)]
    p = s[f"p_{addon}"].to_numpy()
    num = E.true_slopes(s, truth, addon) * p * (1 - p)
    g = pd.DataFrame({"kind": s["kind"].to_numpy(), "num": num, "p": p}).groupby("kind")[["num", "p"]].mean()
    u = pd.Series(shares).reindex(g.index).fillna(0)
    return float((u * g["num"]).sum() / (u * g["p"]).sum())


def universe(offers, addon, shares, b=200, seed=0):
    """Elasticity for the universe: as sampled, raked to the universe mix, and MRP.

    MRP: one estimate per cell (store kind x a business-traveller proxy), partially pooled within
    kind, then weighted by the universe's cell shares (kind share from outside, cell mix within
    kind from the sample).
    """
    a = _ab(offers, addon)
    plain = boot(a, "y", "lf", "store_id", b=b, seed=seed)
    wt = rake(a, {"kind": shares})
    post = boot(a, "y", "lf", "store_id", b=b, seed=seed, weight=wt)
    rows = []
    for (k, c), d in a.groupby(["kind", "proxy"]):
        r = I.ab_effect(d, "y", "lf")
        m = d["y"].mean()
        rows.append({"kind": k, "proxy": c, "n": len(d), "mean": m, "est": r["coef"] / m, "se": r["se"] / m})
    cells = pd.DataFrame(rows)
    cells = cells.merge(thin.shrink(cells, "kind")[["kind", "proxy", "post"]], on=["kind", "proxy"])
    within = cells["n"] / cells.groupby("kind")["n"].transform("sum")
    cells["u"] = cells["kind"].map(shares) * within
    mrp = float((cells["u"] * cells["post"] * cells["mean"]).sum() / (cells["u"] * cells["mean"]).sum())
    share_sample = a["kind"].value_counts(normalize=True).to_dict()
    return {"sample_mix": share_sample, "plain": plain, "raked": post, "mrp": mrp, "cells": cells}


# --- out of the tested range -----------------------------------------------------------------

def _design(a, lf):
    return pd.DataFrame({"lf": lf, "log_rate": np.log(a["base_rate"]), "corp": a["corporate_code"].astype(float),
                         "log_lead": np.log1p(a["lead_days"]), "length": a["length"].astype(float),
                         "airport": (a["kind"] == "airport").astype(float)})


def out_of_range(offers, sessions, truth, addon, factors=(0.90, 1.00, 1.10, 1.32, 1.54)):
    """Average take if every A/B offer saw the add-on at `factor` times its historical price.

    Fitted on the A/B (factors 0.90 to 1.10). Beyond 1.10 every model extrapolates.
    """
    a = _ab(offers, addon)
    y = a["y"].to_numpy()
    X0 = _design(a, a["lf"].to_numpy())
    lin = sm.OLS(y, sm.add_constant(X0)).fit()
    Xq = X0.assign(lf2=X0["lf"] ** 2)
    quad = sm.OLS(y, sm.add_constant(Xq)).fit()
    lgt = sm.GLM(y, sm.add_constant(X0), family=sm.families.Binomial()).fit()
    gbm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(X0, y)

    s = sessions.set_index("session_id").loc[a["session_id"]]
    p = s[f"p_{addon}"].to_numpy()
    slope = E.true_slopes(s.reset_index(), truth, addon)
    f0 = a[f"factor_{addon}"].to_numpy()
    rows = []
    for F in factors:
        Xf = _design(a, np.full(len(a), np.log(F)))
        tr = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + slope * np.log(F / f0))))
        rows.append({"factor": F, "truth": float(tr.mean()),
                     "Linear in log price": float(lin.predict(sm.add_constant(Xf, has_constant="add")).mean()),
                     "Quadratic in log price": float(quad.predict(sm.add_constant(Xf.assign(lf2=Xf["lf"] ** 2), has_constant="add")).mean()),
                     "Boosting": float(gbm.predict_proba(Xf)[:, 1].mean()),
                     "Logit in log price": float(lgt.predict(sm.add_constant(Xf, has_constant="add")).mean())})
    return pd.DataFrame(rows)


# --- coverage over redrawn worlds ------------------------------------------------------------

CLUSTERS = {"offer": "row", "store-week": "store_week", "store": "store_id"}


def coverage(overrides, reps=100, b=200, seed0=1000, addon="ldw"):
    """Draw the world again `reps` times; for each, 95% bootstrap intervals by cluster type.

    Two targets. covers_world: this world's own mean (same stores, more customers). covers_process:
    the mean over all redrawn worlds (new stores from the same process), the question a manager
    asks about a store not yet open or a year not yet seen.
    """
    from anc import world
    rows = []
    for r in range(reps):
        cfg = world.load_config(**overrides, seed=seed0 + r)
        w = world.generate(cfg)
        o = world.observe(w, cfg)
        s = w["sessions"]
        pre = I._booked(o["offers"], "none")
        pre["y"] = pre[f"take_{addon}"].astype(float)
        ab = _ab(o["offers"], addon)
        targets = {"take_rate": (pre, None, float(s.loc[s["booked"] & (s["arm"] == "none"), f"p_{addon}"].mean())),
                   "ab_elasticity": (ab, "lf", E.true_elasticity(s, w["truth"], addon, mask=s["booked"] & (s["arm"] != "none")))}
        for stat, (d, x, tw) in targets.items():
            d = d.assign(row=np.arange(len(d)),
                         store_week=d["store_id"] + "|" + pd.to_datetime(d["pickup_date"]).dt.strftime("%G-%V"))
            for name, col in CLUSTERS.items():
                bt = boot(d, "y", x, col, b=b, seed=r)
                rows.append({"rep": r, "stat": stat, "cluster": name, **bt, "truth_world": tw})
    cov = pd.DataFrame(rows)
    cov["truth_process"] = cov.groupby("stat")["truth_world"].transform("mean")
    cov["covers_world"] = (cov["lo"] <= cov["truth_world"]) & (cov["truth_world"] <= cov["hi"])
    cov["covers_process"] = (cov["lo"] <= cov["truth_process"]) & (cov["truth_process"] <= cov["hi"])
    return cov
