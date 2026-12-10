"""Section 5.2: store-level price response when most stores sell little.

Store elasticities come from the A/B test (the only clean price variation per store). Small
stores get noisy estimates; partial pooling borrows strength from the region or from a group of
similar stores. The hierarchical model is a normal approximation fitted by empirical Bayes
(DerSimonian-Laird variance, precision-weighted means), with an optional prior on the overall mean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from anc.identify import _booked, tsls


def store_estimates(offers, addon):
    b = _booked(offers, "ab")
    b["lf"] = np.log(b[f"factor_{addon}"])
    b["y"] = b[f"take_{addon}"].astype(float)
    rows = []
    for sid, g in b.groupby("store_id"):
        m = g["y"].mean()
        if g["lf"].std() == 0 or m == 0 or len(g) < 10:
            rows.append({"store_id": sid, "n": len(g), "mean_take": m, "est": np.nan, "se": np.nan})
            continue
        r = tsls(g, "y", "lf", [], fe="car_class")
        rows.append({"store_id": sid, "n": len(g), "mean_take": m, "est": r["coef"] / m, "se": r["se"] / m})
    return pd.DataFrame(rows)


def dersimonian_laird(est, se):
    est, se = np.asarray(est, float), np.asarray(se, float)
    w = 1 / se ** 2
    mu = (w * est).sum() / w.sum()
    q = (w * (est - mu) ** 2).sum()
    c = w.sum() - (w ** 2).sum() / w.sum()
    return float(max(0.0, (q - (len(est) - 1)) / c)) if c > 0 else 0.0


def _combine(est, se, tau2):
    w = 1 / (np.asarray(se) ** 2 + tau2)
    mu = float((w * est).sum() / w.sum())
    return mu, float(np.sqrt(1 / w.sum()))


def shrink(est, group, prior=None):
    """Two levels: stores within groups, groups around an overall mean (optionally with a prior)."""
    e = est.dropna(subset=["est", "se"]).copy()
    tau_s = dersimonian_laird(e["est"] - e.groupby(group)["est"].transform("mean"), e["se"]) if e[group].nunique() < len(e) else 0.0
    gs = []
    for g, d in e.groupby(group):
        m, s = _combine(d["est"], d["se"], tau_s)
        gs.append({group: g, "g_est": m, "g_se": s})
    gs = pd.DataFrame(gs)
    tau_g = dersimonian_laird(gs["g_est"], gs["g_se"]) if len(gs) > 1 else 0.0
    mu, mu_se = _combine(gs["g_est"], gs["g_se"], tau_g)
    if prior is not None:
        m0, s0 = prior
        prec = 1 / mu_se ** 2 + 1 / s0 ** 2
        mu = (mu / mu_se ** 2 + m0 / s0 ** 2) / prec
    wg = tau_g / (tau_g + gs["g_se"] ** 2) if tau_g > 0 else 0.0
    gs["g_post"] = wg * gs["g_est"] + (1 - wg) * mu
    e = e.merge(gs[[group, "g_post"]], on=group)
    ws = tau_s / (tau_s + e["se"] ** 2) if tau_s > 0 else 0.0
    e["post"] = ws * e["est"] + (1 - ws) * e["g_post"]
    e.attrs.update(mu=mu, tau_store=np.sqrt(tau_s), tau_group=np.sqrt(tau_g))
    return e


def target_encode(train, key, y, m=50):
    """Mean of y per key, shrunk toward the overall mean with m pseudo-observations."""
    g = train.groupby(key)[y].agg(["sum", "count"])
    glob = train[y].mean()
    return (g["sum"] + m * glob) / (g["count"] + m)


def store_groups(offers, stores):
    """Groups from attributes known without the add-on data: store kind and booking volume."""
    vol = offers.loc[offers["booked"]].groupby("store_id").size()
    st = stores.set_index("store_id").assign(volume=vol).fillna({"volume": 0})
    st["size"] = pd.qcut(st["volume"].rank(method="first"), 3, labels=["small", "medium", "large"])
    st["cluster"] = st["kind"] + "-" + st["size"].astype(str)
    return st.reset_index()


def scoreboard(offers, stores, truth, addon, priors=None):
    """Error of each store-elasticity estimate against the truth, by store size."""
    est = store_estimates(offers, addon)
    st = store_groups(offers, stores)
    est = est.merge(st[["store_id", "region", "kind", "size", "cluster"]], on="store_id")
    est["truth"] = est["store_id"].map(truth)
    ok = est.dropna(subset=["est", "se"])
    pooled, _ = _combine(ok["est"], ok["se"], 0.0)
    methods = {
        "no pooling": est.set_index("store_id")["est"],
        "complete pooling": pd.Series(pooled, index=est["store_id"]),
        "partial pooling (region)": shrink(est, "region").set_index("store_id")["post"],
        "partial pooling (kind and size)": shrink(est, "cluster").set_index("store_id")["post"],
    }
    for name, pr in (priors or {}).items():
        methods[name] = shrink(est, "region", prior=pr).set_index("store_id")["post"]
    rows = []
    base = est.set_index("store_id")
    for name, v in methods.items():
        err = (v.reindex(base.index) - base["truth"])
        for size in ("small", "medium", "large", "all"):
            m = base["size"].astype(str).eq(size) if size != "all" else pd.Series(True, index=base.index)
            e = err[m]
            rows.append({"method": name, "size": size, "rmse": float(np.sqrt(np.nanmean(e ** 2))),
                         "missing": int(e.isna().sum()), "stores": int(m.sum())})
    return pd.DataFrame(rows)


# --- prediction with few data: fewer parameters, encodings, public variables -----------------

def _features(b, addon, basis):
    from anc.identify import log_index
    pk = pd.to_datetime(b["pickup_date"])
    return pd.DataFrame({
        "lx": log_index(b, addon, basis).to_numpy(),
        "corp": b["corporate_code"].astype(float).to_numpy(),
        "log_lead": np.log1p(b["lead_days"]).to_numpy(),
        "length": b["length"].astype(float).to_numpy(),
        "airport": (b["kind"] == "airport").astype(float).to_numpy(),
        "weekend": (pk.dt.dayofweek >= 4).astype(float).to_numpy(),
    })


def compare_models(offers, stores, addon, split, start=None):
    """Out-of-time log loss, overall and in small stores, plus the price response each model implies."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss

    from anc.identify import BASIS
    b = offers.loc[offers["booked"] & offers["logged_full"]].copy()
    if start is not None:
        b = b.loc[pd.to_datetime(b["pickup_date"]) >= start]
    pk = pd.to_datetime(b["pickup_date"])
    tr, te = b.loc[pk < split], b.loc[pk >= split]
    y_tr, y_te = tr[f"take_{addon}"].astype(int), te[f"take_{addon}"].astype(int)
    X_tr, X_te = _features(tr, addon, BASIS[addon]), _features(te, addon, BASIS[addon])
    size = store_groups(offers, stores).set_index("store_id")["size"].astype(str)
    small = te["store_id"].map(size).eq("small").to_numpy()

    enc = target_encode(tr.assign(y=y_tr.to_numpy()), "store_id", "y", m=50)
    glob = y_tr.mean()
    X_tr_e = X_tr.assign(store_rate=tr["store_id"].map(enc).fillna(glob).to_numpy())
    X_te_e = X_te.assign(store_rate=te["store_id"].map(enc).fillna(glob).to_numpy())
    raw = tr.groupby("store_id")["store_id"].size()
    raw_rate = tr.assign(y=y_tr.to_numpy()).groupby("store_id")["y"].mean()
    X_tr_r = X_tr.assign(store_rate=tr["store_id"].map(raw_rate).to_numpy())
    X_te_r = X_te.assign(store_rate=te["store_id"].map(raw_rate).fillna(glob).to_numpy())

    def gb_frame(d, X):
        out = X.copy()
        out["store"] = d["store_id"].str[1:].astype(int).to_numpy()
        out["car_class"] = pd.Categorical(d["car_class"], categories=["economy", "compact", "midsize", "suv", "luxury"]).codes
        out["month"] = pd.to_datetime(d["pickup_date"]).dt.month.to_numpy()
        out["dow"] = pd.to_datetime(d["pickup_date"]).dt.dayofweek.to_numpy()
        out["util"] = d["util_forecast"].to_numpy()
        out["step"] = d["step_mult"].to_numpy()
        return out

    models = {
        "logit, few variables": (LogisticRegression(C=1e6, max_iter=2000), X_tr, X_te),
        "logit + store rate, raw": (LogisticRegression(C=1e6, max_iter=2000), X_tr_r, X_te_r),
        "logit + store rate, shrunk": (LogisticRegression(C=1e6, max_iter=2000), X_tr_e, X_te_e),
        "gradient boosting, all variables": (
            HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                           categorical_features=[6, 7], random_state=0),
            gb_frame(tr, X_tr), gb_frame(te, X_te)),
    }
    rows = []
    for name, (m, A, B) in models.items():
        m.fit(A, y_tr)
        p = m.predict_proba(B)[:, 1]
        B2 = B.copy()
        B2["lx"] = B2["lx"] + 0.01
        p2 = m.predict_proba(B2)[:, 1]
        rows.append({"model": name, "log_loss": log_loss(y_te, p), "log_loss_small": log_loss(y_te[small], p[small]),
                     "elasticity": float((p2 - p).mean() / 0.01 / p.mean()), "parameters": _n_params(m, A)})
    del raw
    return pd.DataFrame(rows)


def _n_params(m, X):
    if hasattr(m, "coef_"):
        return int(m.coef_.size + 1)
    return int(sum(getattr(p, "get_n_leaf_nodes", lambda: 0)() for it in m._predictors for p in it))


def demand_forecast(offers, store_days, stores, split):
    """Bookings per store and day: store history alone against history plus public series.

    Only what is known when the forecast is made enters: TSA traffic on the same weekday 364 days
    earlier (holidays and season, a year ahead) and how often the store had bad weather in the same
    calendar month of the training period. Same-day traffic and weather are not used: they are
    only known after the fact.
    """
    import statsmodels.api as sm

    from anc import public
    bk = offers.loc[offers["booked"]].assign(date=lambda d: pd.to_datetime(d["pickup_date"]))
    cnt = bk.groupby(["store_id", "date"]).size().rename("y")
    sd = store_days[["store_id", "date", "bad_weather"]].copy()
    sd["date"] = pd.to_datetime(sd["date"])
    d = sd.merge(cnt, on=["store_id", "date"], how="left").fillna({"y": 0})
    pub = public.load()["daily"][["date", "tsa_mult"]].copy()
    pub["date"] = pub["date"] + pd.Timedelta(days=364)
    d = d.merge(pub.rename(columns={"tsa_mult": "tsa_lag"}), on="date", how="left")
    d["dow"] = d["date"].dt.dayofweek
    d["month"] = d["date"].dt.month
    tr, te = d.loc[d["date"] < split].copy(), d.loc[d["date"] >= split].copy()
    clim = tr.groupby(["store_id", "month"])["bad_weather"].mean().rename("bad_clim")
    tr, te = tr.join(clim, on=["store_id", "month"]), te.join(clim, on=["store_id", "month"])

    hist = tr.groupby(["store_id", "dow"])["y"].mean().rename("pred")
    te["pred_hist"] = te.join(hist, on=["store_id", "dow"])["pred"].fillna(0).to_numpy()

    def design(x):
        X = pd.get_dummies(x["store_id"], prefix="s", dtype=float)
        X = X.join(pd.get_dummies(x["dow"], prefix="d", drop_first=True, dtype=float))
        X["log_tsa_lag"] = np.log(x["tsa_lag"])
        X["bad_clim"] = x["bad_clim"].fillna(0).astype(float)
        return X
    trp = tr.dropna(subset=["tsa_lag"])
    Xtr = design(trp)
    Xte = design(te).reindex(columns=Xtr.columns, fill_value=0.0)
    fit = sm.GLM(trp["y"], Xtr, family=sm.families.Poisson()).fit()
    te["pred_pub"] = fit.predict(Xte).to_numpy()

    size = store_groups(offers, stores).set_index("store_id")["size"].astype(str)
    te["size"] = te["store_id"].map(size)
    wk = te.assign(week=te["date"].dt.to_period("W")).groupby(["store_id", "size", "week"])[["y", "pred_hist", "pred_pub"]].sum().reset_index()
    rows = []
    for sz in ("small", "medium", "large", "all"):
        g = wk if sz == "all" else wk.loc[wk["size"] == sz]
        for name, col in (("store history only", "pred_hist"), ("store history + public series", "pred_pub")):
            rows.append({"size": sz, "model": name, "wape": float((g[col] - g["y"]).abs().sum() / g["y"].sum())})
    return pd.DataFrame(rows)
