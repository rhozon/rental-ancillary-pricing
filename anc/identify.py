"""Section 5.1: learning a price response when the add-on price never moved.

Every estimator returns the elasticity of take with respect to the add-on price, in the same
currency as `estimands.true_elasticity`: a linear-probability slope on the log price index
divided by the mean take rate of the sample it was fitted on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

STEPS = (0.70, 0.85)


# --- generic tools ---------------------------------------------------------------------------

def to_cells(df, keys, y):
    """Identical rows collapse into one cell with n offers and k takes."""
    return df.groupby(keys, as_index=False).agg(n=(y, "size"), k=(y, "sum"))


def logit(df, y, xcols, n=None):
    X = sm.add_constant(df[xcols].astype(float), has_constant="add")
    if n is None:
        fit = sm.GLM(df[y].astype(float), X, family=sm.families.Binomial()).fit()
    else:
        fit = sm.GLM(df[y] / df[n], X, family=sm.families.Binomial(), var_weights=df[n]).fit()
    return {"params": fit.params.to_numpy(), "bse": fit.bse.to_numpy(), "names": list(X.columns)}


def _demean(df, cols, fe):
    if fe is None:
        return df[cols].astype(float) - df[cols].astype(float).mean()
    keys = [fe] if isinstance(fe, str) else list(fe)
    return df[cols].astype(float) - df.groupby(keys)[cols].transform("mean")


def _sandwich(X, e, cluster=None):
    bread = np.linalg.inv(X.T @ X)
    if cluster is None:
        meat = (X * e[:, None] ** 2).T @ X
        k = X.shape[0] / max(X.shape[0] - X.shape[1], 1)
    else:
        s = pd.DataFrame(X * e[:, None]).groupby(np.asarray(cluster)).sum().to_numpy()
        meat = s.T @ s
        g = s.shape[0]
        k = g / max(g - 1, 1)
    return k * bread @ meat @ bread


def tsls(df, y, x, instruments, fe=None, controls=(), cluster=None):
    """Two-stage least squares with fixed effects absorbed by demeaning. No instruments = OLS."""
    controls = list(controls)
    cols = [y, x] + list(instruments) + controls
    d = _demean(df, cols, fe)
    W = d[controls].to_numpy() if controls else np.empty((len(d), 0))
    xv = d[x].to_numpy()
    first_F = np.nan
    if instruments:
        Z = np.column_stack([d[list(instruments)].to_numpy(), W])
        g, *_ = np.linalg.lstsq(Z, xv, rcond=None)
        xhat = Z @ g
        V1 = _sandwich(Z, xv - xhat, cluster)
        k = len(instruments)
        gi = g[:k]
        first_F = float(gi @ np.linalg.solve(V1[:k, :k], gi) / k)
    else:
        xhat = xv
    Xh = np.column_stack([xhat, W])
    Xr = np.column_stack([xv, W])
    b, *_ = np.linalg.lstsq(Xh, d[y].to_numpy(), rcond=None)
    e = d[y].to_numpy() - Xr @ b
    V = _sandwich(Xh, e, cluster)
    return {"coef": float(b[0]), "se": float(np.sqrt(V[0, 0])), "first_stage_F": first_F, "n": len(d)}


def rd_jump(x, y, cutoff, h, kernel="triangular", controls=None, cluster=None):
    """Local linear jump of y at the cutoff, separate slopes on each side.

    Fixed bandwidth h, no bias correction. `controls` (an n x k array) enter linearly, to absorb a
    jump in observed customer mix; `cluster` gives standard errors clustered by that label.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = x - cutoff
    k = np.abs(r) < h
    r, yy = r[k], y[k]
    wts = (1 - np.abs(r) / h) if kernel == "triangular" else np.ones_like(r)
    d = (r >= 0).astype(float)
    X = np.column_stack([np.ones_like(r), d, r, d * r])
    if controls is not None:
        C = np.asarray(controls, float)[k]
        X = np.column_stack([X, C - C.mean(axis=0)])
    sw = np.sqrt(wts)
    b, *_ = np.linalg.lstsq(X * sw[:, None], yy * sw, rcond=None)
    e = (yy - X @ b) * sw
    V = _sandwich(X * sw[:, None], e, None if cluster is None else np.asarray(cluster)[k])
    return {"jump": float(b[1]), "se": float(np.sqrt(V[1, 1])), "n": int(k.sum())}


def ab_effect(df, y, d, covariate=None, fe=None):
    """Effect of a randomised regressor; CUPED subtracts theta * (covariate - mean)."""
    data = df.copy()
    if covariate is not None:
        c = data[covariate].astype(float)
        theta = np.cov(data[y].astype(float), c)[0, 1] / c.var()
        data[y] = data[y].astype(float) - theta * (c - c.mean())
    r = tsls(data, y, d, [], fe=fe)
    return {"coef": r["coef"], "se": r["se"], "n": r["n"]}


# --- the add-on data -------------------------------------------------------------------------

def log_index(df, addon, basis):
    price = df[f"price_{addon}"]
    if basis == "ratio":
        return np.log(price / df["base_rate"])
    if basis == "fuel":
        return np.log(price / df["fuel_value"])
    return np.log(price)


BASIS = {"ldw": "ratio", "sli": "ratio", "fuel": "fuel", "rsa": "absolute", "seat": "absolute"}


def _booked(offers, arm=None):
    b = offers.loc[offers["booked"]].copy()
    if arm == "none":
        b = b.loc[b["arm"] == "none"]
    elif arm == "ab":
        b = b.loc[b["arm"] != "none"]
    elif arm == "unpriced":  # add-on at its historical price: pre-period and control arm
        b = b.loc[b["arm"] != "treatment"]
    b["cell"] = b["store_id"] + "|" + b["car_class"].astype(str)
    b["dow"] = pd.to_datetime(b["pickup_date"]).dt.dayofweek
    return b


def _el(coef, se, mean):
    return {"elasticity": coef / mean, "se": se / mean, "mean_take": mean}


def naive(offers, addon, basis=None):
    """Take on the log price index across days, within store and car class: what the history offers."""
    b = _booked(offers, "none")
    b["lx"] = log_index(b, addon, basis or BASIS[addon])
    b["y"] = b[f"take_{addon}"].astype(float)
    r = tsls(b, "y", "lx", [], fe="cell", cluster=b["store_id"])
    return {**_el(r["coef"], r["se"], b["y"].mean()), "n": r["n"], "method": "naive"}


def negative_control(offers, addons):
    """Take on the log base rate, within store and class, before the experiment."""
    b = _booked(offers, "none")
    b["lb"] = np.log(b["base_rate"])
    rows = {}
    for a in addons:
        b["y"] = b[f"take_{a}"].astype(float)
        r = tsls(b, "y", "lb", [], fe="cell", cluster=b["store_id"])
        rows[a] = {"coef": r["coef"], "se": r["se"], "basis": BASIS[a]}
    return pd.DataFrame(rows).T


def ratio_bins(offers, addon, q=10):
    b = _booked(offers, "none")
    b["x"] = np.exp(log_index(b, addon, BASIS[addon]))
    b["bin"] = pd.qcut(b["x"], q, duplicates="drop")
    return b.groupby("bin", observed=True).agg(x=("x", "median"), take=(f"take_{addon}", "mean"), n=("x", "size")).reset_index(drop=True)


RD_CONTROLS = ("corporate_code", "log_lead", "length")


def rd(offers, addon, h=0.05, controls=False):
    """Fuzzy regression discontinuity at the utilisation steps of the base-rate rule.

    Standard errors cluster by store. With controls=True, corporate code, log lead time and
    rental length enter the local regressions, absorbing the observed part of the jump in
    customer mix above each step (the unobserved part, business versus leisure, stays).
    """
    b = _booked(offers, "unpriced")
    b["lx"] = log_index(b, addon, BASIS[addon])
    b["y"] = b[f"take_{addon}"].astype(float)
    b["log_lead"] = np.log1p(b["lead_days"])
    C = b[list(RD_CONTROLS)].astype(float).to_numpy() if controls else None
    parts = []
    for c in STEPS:
        jy = rd_jump(b["util_forecast"], b["y"], c, h, controls=C, cluster=b["store_id"])
        jx = rd_jump(b["util_forecast"], b["lx"], c, h, controls=C, cluster=b["store_id"])
        wald = jy["jump"] / jx["jump"]
        se = abs(jy["se"] / jx["jump"])
        near = (b["util_forecast"] - c).abs() < h
        parts.append({"cutoff": c, "jump_take": jy["jump"], "jump_logx": jx["jump"], "wald": wald, "se": se,
                      "mean_take": b.loc[near, "y"].mean(), "n": jy["n"]})
    p = pd.DataFrame(parts)
    w = 1 / p["se"] ** 2
    coef = float((w * p["wald"]).sum() / w.sum())
    se = float(np.sqrt(1 / w.sum()))
    mean = float((w * p["mean_take"]).sum() / w.sum())
    return {**_el(coef, se, mean), "n": int(p["n"].sum()), "method": "rd_controls" if controls else "rd", "parts": p}


def rd_balance(offers, h=0.05):
    """Does the customer mix jump at the steps? Corporate-code share and lead time."""
    b = _booked(offers, "unpriced")
    out = []
    for c in STEPS:
        for v in ("corporate_code", "lead_days", "length"):
            r = rd_jump(b["util_forecast"], b[v].astype(float), c, h, cluster=b["store_id"])
            out.append({"cutoff": c, "variable": v, "jump": r["jump"], "se": r["se"]})
    return pd.DataFrame(out)


def iv(offers, calendar, addon, instrument="market_index", store_days=None, stores=None, exclude=None):
    """Instrument the log price index with a shifter of the base rate.

    The market index moves once a month, so standard errors cluster by month: there are only as
    many independent shifts as months. `exclude` drops a (start, end) pickup window.
    """
    b = _booked(offers, "none")
    if exclude is not None:
        pk = pd.to_datetime(b["pickup_date"])
        b = b.loc[~((pk >= exclude[0]) & (pk <= exclude[1]))]
    b["lx"] = log_index(b, addon, BASIS[addon])
    b["y"] = b[f"take_{addon}"].astype(float)
    b["date"] = pd.to_datetime(b["pickup_date"])
    cal = calendar[["date", "market_index"]].copy()
    b = b.merge(cal, on="date", how="left")
    if instrument == "region_rate":
        sd = store_days.merge(stores[["store_id", "region"]], on="store_id")
        sd["lr"] = np.log(sd["base_rate_economy"])
        tot = sd.groupby(["region", "date"])["lr"].agg(["sum", "count"]).reset_index()
        b = b.merge(sd[["store_id", "date", "lr"]], on=["store_id", "date"], how="left").merge(tot, on=["region", "date"], how="left")
        b["z"] = (b["sum"] - b["lr"]) / (b["count"] - 1)
        b = b.loc[b["count"] > 1]
    else:
        b["z"] = np.log(b[instrument])
    month = pd.get_dummies(b["date"].dt.month, prefix="m", drop_first=True, dtype=float)
    dow = pd.get_dummies(b["dow"], prefix="d", drop_first=True, dtype=float)
    b = pd.concat([b.reset_index(drop=True), month.reset_index(drop=True), dow.reset_index(drop=True)], axis=1)
    controls = list(month.columns) + list(dow.columns)
    r = tsls(b, "y", "lx", ["z"], fe="cell", controls=controls, cluster=b["date"].dt.to_period("M").astype(str))
    return {**_el(r["coef"], r["se"], b["y"].mean()), "first_stage_F": r["first_stage_F"], "n": r["n"],
            "method": f"iv_{instrument}"}


def experiment(offers, addon, cuped=False, adjust=False):
    """User-level A/B: take on the log of the randomised price factor.

    cuped: subtract the store-and-class take rate before the test. adjust: also absorb store and
    class and control for corporate code, lead time and rental length.
    """
    b = _booked(offers, "ab")
    b["lf"] = np.log(b[f"factor_{addon}"])
    b["y"] = b[f"take_{addon}"].astype(float)
    if adjust:
        b["corp"] = b["corporate_code"].astype(float)
        b["log_lead"] = np.log1p(b["lead_days"])
        r = tsls(b, "y", "lf", [], fe="cell", controls=["corp", "log_lead", "length"])
        return {**_el(r["coef"], r["se"], b["y"].mean()), "n": r["n"], "method": "ab_adjusted"}
    cov = None
    if cuped:
        pre = _booked(offers, "none").groupby("cell")[f"take_{addon}"].mean().rename("pre_take")
        b = b.merge(pre, left_on="cell", right_index=True, how="left")
        b["pre_take"] = b["pre_take"].fillna(b["y"].mean())
        cov = "pre_take"
    r = ab_effect(b, "y", "lf", covariate=cov)
    return {**_el(r["coef"], r["se"], b["y"].mean()), "n": r["n"], "method": "ab_cuped" if cuped else "ab"}


def mde(se, alpha_z=1.96, power_z=0.84):
    return (alpha_z + power_z) * se
