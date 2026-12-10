"""Section 5.3: offers that were never logged.

Before full logging began, only completed bookings were kept: an offer abandoned at the add-on
screen left no row. Abandonment rises with the add-on prices relative to the base rate, so the
missing rows are not a random subset. The tools here classify the mechanism with the months that
were logged in full, rebuild the lost offers by weighting and multiple imputation, and bound what
cannot be pinned down.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from anc import identify as I

FULL_FROM = "2025-03-01"


def q_index(df):
    """Add-on prices on the screen (protection, liability, roadside) over the base rate."""
    return ((df["price_ldw"] + df["price_sli"] + df["price_rsa"]) / df["base_rate"]).to_numpy()


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _full(offers, full_from=FULL_FROM, months=None):
    f = offers.loc[offers["logged_full"]].copy()
    if months is not None:
        end = pd.Timestamp(full_from) + pd.DateOffset(months=months)
        f = f.loc[pd.to_datetime(f["search_date"]) < end]
    return f


def mechanism(offers, full_from=FULL_FROM):
    """What the fully logged months say about who goes missing.

    Under missing completely at random, booked and abandoned offers would show the same price
    index. A large gap rules that out. Whether abandonment also depends on something unobserved
    (missing not at random) cannot be tested from these data.
    """
    f = _full(offers, full_from)
    q = q_index(f)
    ab = ~f["booked"].to_numpy()
    qb, qa = q[~ab], q[ab]
    se = np.sqrt(qb.var() / len(qb) + qa.var() / len(qa))
    sd = pd.to_datetime(offers["search_date"])
    pre = offers.loc[sd < pd.Timestamp(full_from)]
    days_pre = sd[sd < pd.Timestamp(full_from)].dt.normalize().nunique()
    days_full = pd.to_datetime(f["search_date"]).dt.normalize().nunique()
    return {"abandon_rate_full": float(ab.mean()), "q_booked": float(qb.mean()), "q_abandoned": float(qa.mean()),
            "mcar_z": float((qa.mean() - qb.mean()) / se),
            "rows_per_day_pre": len(pre) / days_pre, "rows_per_day_full": len(f) / days_full,
            "bookings_per_day_pre": float(pre["booked"].sum() / days_pre),
            "bookings_per_day_full": float(f["booked"].sum() / days_full)}


def abandon_model(offers, full_from=FULL_FROM, months=None):
    """Logit of abandonment on the price index, fitted on fully logged offers."""
    f = _full(offers, full_from, months)
    X = sm.add_constant(q_index(f))
    fit = sm.GLM((~f["booked"]).astype(float).to_numpy(), X, family=sm.families.Binomial()).fit()
    return {"params": fit.params, "cov": fit.cov_params(), "slope": float(fit.params[1]),
            "slope_se": float(fit.bse[1]), "n": len(f), "rate": float((~f["booked"]).mean())}


def impute_pre(offers, full_from=FULL_FROM, m=20, seed=0, months=None, addons=("ldw", "sli", "fuel", "rsa")):
    """Rebuild the abandoned offers before full logging.

    Each booked offer with price index q stands for 1 / (1 - a(q)) offers, a(q) the abandonment
    probability from the fully logged months. Multiple imputation draws the logit coefficients m
    times so the estimate carries the model's uncertainty (Rubin's rules), on top of the sampling
    noise in how many offers were lost behind each booking.
    """
    fit = abandon_model(offers, full_from, months)
    pre = offers.loc[(pd.to_datetime(offers["search_date"]) < pd.Timestamp(full_from)) & offers["booked"]]
    X = sm.add_constant(q_index(pre))
    B = len(pre)
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(np.asarray(fit["params"]), np.asarray(fit["cov"]), m)
    rates, within, lost = [], [], []
    for beta in draws:
        p = _sigmoid(X @ beta)
        A = float((p / (1 - p)).sum())
        var_A = float((p / (1 - p) ** 2).sum())
        rates.append(A / (A + B))
        within.append(var_A * (B / (A + B) ** 2) ** 2)
        lost.append(1 / (1 - p))
    rates = np.array(rates)
    W, Bv = float(np.mean(within)), float(rates.var(ddof=1))
    w = np.mean(lost, axis=0)
    sold = {a: {"ignore": float(pre[f"take_{a}"].mean()), "weighted": float(pre[f"take_{a}"].sum() / w.sum())}
            for a in addons}
    return {"ignore": 0.0, "carry_over": fit["rate"], "estimate": float(rates.mean()),
            "se_within": float(np.sqrt(W)), "se_total": float(np.sqrt(W + (1 + 1 / m) * Bv)),
            "booked_pre": B, "sold_per_offer": sold}


def bounds_pre(offers, full_from=FULL_FROM):
    """Abandonment before full logging, without a model.

    With no assumption, it can be anything in [0, 1). Assuming the monthly rate stayed within the
    range seen in the logged months at historical prices gives a narrower, stated band.
    """
    f = _full(offers, full_from)
    f = f.loc[f["arm"] != "treatment"]
    monthly = (~f["booked"]).groupby(pd.to_datetime(f["search_date"]).dt.to_period("M")).mean()
    return {"no_assumption": [0.0, 1.0], "stable_months": [float(monthly.min()), float(monthly.max())],
            "months": len(monthly)}


def lee_bounds(df, d, y, observed):
    """Lee (2009) bounds on the effect of d on y among units observed under both arms.

    The arm where more units are observed is trimmed by the excess share, once from the top and
    once from the bottom of its outcome distribution.
    """
    t, c = df.loc[df[d].astype(bool)], df.loc[~df[d].astype(bool)]
    q1, q0 = t[observed].mean(), c[observed].mean()
    yt = np.sort(t.loc[t[observed], y].to_numpy(float))
    yc = np.sort(c.loc[c[observed], y].to_numpy(float))
    naive = yt.mean() - yc.mean()
    if q1 >= q0:
        p = (q1 - q0) / q1
        k = int(round(p * len(yt)))
        lo, hi = yt[: len(yt) - k].mean() - yc.mean(), yt[k:].mean() - yc.mean()
    else:
        p = (q0 - q1) / q0
        k = int(round(p * len(yc)))
        lo, hi = yt.mean() - yc[k:].mean(), yt.mean() - yc[: len(yc) - k].mean()
    return {"lo": float(lo), "hi": float(hi), "naive": float(naive), "trim_share": float(p),
            "observed_treated": float(q1), "observed_control": float(q0)}


def lee_ab(offers, addon):
    """A/B on one add-on, as if only bookings had been logged: high price arm against control."""
    a = offers.loc[offers["arm"] != "none"].copy()
    a = a.loc[(a["arm"] == "control") | (a[f"factor_{addon}"] >= 1.05)]
    a["d"] = a["arm"] == "treatment"
    a["y"] = a[f"take_{addon}"].astype(float)
    return lee_bounds(a, "d", "y", "booked")


def per_offer_ab(offers, addon, outcome="sold"):
    """A/B with the full funnel: add-ons sold per offer (sold) or bookings per offer (booked)."""
    a = offers.loc[offers["arm"] != "none"].copy()
    a["lf"] = np.log(a[f"factor_{addon}"])
    a["y"] = (a["booked"] & a[f"take_{addon}"]).astype(float) if outcome == "sold" else a["booked"].astype(float)
    r = I.ab_effect(a, "y", "lf")
    return {**I._el(r["coef"], r["se"], a["y"].mean()), "n": r["n"]}


def logging_value(offers, months=(1, 2, 4, 6, 10), full_from=FULL_FROM):
    """How fast more months of full logging tighten the abandonment slope and the rebuilt rate."""
    rows = []
    for k in months:
        fit = abandon_model(offers, full_from, months=k)
        imp = impute_pre(offers, full_from, m=20, months=k)
        rows.append({"months": k, "n": fit["n"], "slope": fit["slope"], "slope_se": fit["slope_se"],
                     "pre_rate": imp["estimate"], "pre_rate_se": imp["se_total"]})
    return pd.DataFrame(rows)
