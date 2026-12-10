"""Section 6: business uses once the data problems are handled.

Damage claims priced into the waiver, profit per offer as a function of the waiver price (take,
abandoned bookings and claims together), three pricing policies, a personalised policy evaluated
off-policy on the A/B, a forecast of the take rate with bookings on hand, and a booking-pace alarm
for demand surges the history does not announce.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor

from anc import estimands as E
from anc import extrapolate as X
from anc import missing as M

OTHER = ("sli", "rsa", "seat", "fuel")


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


# --- damage claims ---------------------------------------------------------------------------

def _season(dates):
    m = pd.to_datetime(dates).dt.month
    return np.where(m.isin([12, 1, 2]), "winter", np.where(m.isin([6, 7, 8]), "summer", "other"))


def _claim_frame(df):
    return pd.DataFrame({"car_class": df["car_class"].astype(str).to_numpy(), "region": df["region"].to_numpy(),
                         "season": _season(df["pickup_date"]), "length": df["length"].to_numpy(float)})


def claim_model(offers, claims):
    """Poisson frequency per rental day and gamma severity per claim, from bookings."""
    b = offers.loc[offers["booked"]].merge(claims, on="session_id", how="left")
    b["n_claims"] = b["n_claims"].fillna(0)
    f = _claim_frame(b).assign(n=b["n_claims"].to_numpy())
    freq = smf.glm("n ~ C(car_class) + C(season) + C(region)", f, family=sm.families.Poisson(),
                   offset=np.log(f["length"])).fit()
    c = b.loc[b["n_claims"] > 0]
    sv = _claim_frame(c).assign(per=(c["cost"] / c["n_claims"]).to_numpy(), n=c["n_claims"].to_numpy())
    sev = smf.glm("per ~ C(car_class)", sv, family=sm.families.Gamma(sm.families.links.Log()),
                  var_weights=sv["n"]).fit()
    names = sorted(sv["car_class"].unique())
    by_class = dict(zip(names, sev.predict(pd.DataFrame({"car_class": names}))))
    return {"freq": freq, "sev": sev, "severity_by_class": by_class}


def expected_cost(m, df):
    f = _claim_frame(df)
    return (m["freq"].predict(f, offset=np.log(f["length"])) * m["sev"].predict(f)).to_numpy()


def true_region_mult(sessions, claims_truth, cfg):
    cl = cfg["claims"]
    names = cfg["classes"]["names"]
    s = sessions.set_index("session_id").loc[claims_truth["session_id"]]
    rate = np.array(cfg["classes"]["claim_rate"])[pd.Index(names).get_indexer(s["car_class"])]
    season = pd.Series(_season(s["pickup_date"].reset_index(drop=True))).map(
        {"winter": cl["winter_mult"], "summer": cl["summer_mult"], "other": 1.0}).to_numpy()
    mult = claims_truth["expected_claims"].to_numpy() / (rate * s["length"].to_numpy() * season)
    return pd.Series(mult, index=s["region"].to_numpy()).groupby(level=0).median()


def true_cost(rows, cfg, region_mult):
    cl, cs = cfg["claims"], cfg["classes"]
    i = pd.Index(cs["names"]).get_indexer(rows["car_class"].astype(str))
    season = pd.Series(_season(rows["pickup_date"])).map({"winter": cl["winter_mult"], "summer": cl["summer_mult"], "other": 1.0})
    lam = np.array(cs["claim_rate"])[i] * rows["length"].to_numpy() * season.to_numpy() * rows["region"].map(region_mult).to_numpy()
    return lam * cl["severity_share"] * np.array(cs["car_value"])[i]


# --- profit per offer ------------------------------------------------------------------------

def _rows(offers):
    r = offers.loc[offers["arm"] != "none"].reset_index(drop=True)
    r = r.assign(P0=r["price_ldw"] / r["factor_ldw"], sli0=r["price_sli"] / r["factor_sli"],
                 rsa0=r["price_rsa"] / r["factor_rsa"])
    return r


def _other_revenue(offers, rows):
    ctrl = offers.loc[offers["booked"] & (offers["arm"] == "control")]
    rev = np.zeros(len(rows))
    for a in OTHER:
        price = rows[f"price_{a}"] / rows[f"factor_{a}"]
        per = rows["length"] if a != "fuel" else 1
        rev += ctrl[f"take_{a}"].mean() * price.to_numpy() * np.asarray(per)
    return rev


def _parts(r, a_fn, t_fn, cost, other, margin):
    def profit(F):
        F = np.broadcast_to(np.asarray(F, float), (len(r),))
        q = (F * r["P0"] + r["sli0"] + r["rsa0"]).to_numpy() / r["base_rate"].to_numpy()
        a = a_fn(q)
        t = t_fn(F)
        L = r["length"].to_numpy()
        addon = t * F * r["P0"].to_numpy() * L
        return {"profit": (1 - a) * (margin * r["base_rate"].to_numpy() * L + addon - t * cost + other),
                "book": 1 - a, "addon_revenue": (1 - a) * addon, "claim_cost": (1 - a) * t * cost,
                "addon_only": addon}
    return profit


def profit_models(offers, claims, sessions, truth, claims_truth, cfg, rows=None):
    """Estimated and true profit per offer, each a function of the waiver price factor F per row."""
    r = _rows(offers) if rows is None else rows
    margin = cfg["business"]["base_margin"]
    other = _other_revenue(offers, r)

    fit = M.abandon_model(offers)
    beta = np.asarray(fit["params"])
    ab = X._ab(offers, "ldw")
    lgt = sm.GLM(ab["y"].to_numpy(), sm.add_constant(X._design(ab, ab["lf"].to_numpy())),
                 family=sm.families.Binomial()).fit()
    est_t = lambda F: lgt.predict(sm.add_constant(X._design(r, np.log(F)), has_constant="add")).to_numpy()
    est = _parts(r, lambda q: _sigmoid(beta[0] + beta[1] * q), est_t,
                 expected_cost(claim_model(offers, claims), r), other, margin)

    s = sessions.set_index("session_id").loc[r["session_id"]].reset_index()
    p, slope, f0 = s["p_ldw"].to_numpy(), E.true_slopes(s, truth, "ldw"), r["factor_ldw"].to_numpy()
    ac = cfg["abandon"]
    tru = _parts(r, lambda q: _sigmoid(ac["a"] + ac["slope"] * (q - ac["ref"])),
                 lambda F: _sigmoid(np.log(p / (1 - p)) + slope * np.log(F / f0)),
                 true_cost(r, cfg, true_region_mult(sessions, claims_truth, cfg)), other, margin)
    return est, tru, r


def policies(offers, claims, sessions, truth, claims_truth, cfg, grid=None):
    """Fixed price, the add-on revenue rule, the estimated profit optimum and the oracle."""
    biz = cfg["business"]
    grid = np.round(np.arange(0.70, 1.61, 0.01), 2) if grid is None else grid
    est, tru, r = profit_models(offers, claims, sessions, truth, claims_truth, cfg)
    curve = pd.DataFrame([{"factor": F, **{f"est_{k}": float(v.mean()) for k, v in est(F).items()},
                           **{f"true_{k}": float(v.mean()) for k, v in tru(F).items()}} for F in grid])
    ok = curve["factor"].between(biz["floor"] - 1e-9, biz["cap"] + 1e-9)
    pick = {"Fixed price": 1.0,
            "Add-on revenue rule": curve.loc[ok].sort_values("est_addon_only").iloc[-1]["factor"],
            "Estimated profit optimum": curve.loc[ok].sort_values("est_profit").iloc[-1]["factor"],
            "Oracle optimum": curve.loc[ok].sort_values("true_profit").iloc[-1]["factor"]}
    rows = []
    for name, F in pick.items():
        c = curve.loc[np.isclose(curve["factor"], F)].iloc[0]
        rows.append({"policy": name, "factor": float(F), "est_profit": c["est_profit"], "true_profit": c["true_profit"],
                     "true_bookings": c["true_book"], "true_addon_revenue": c["true_addon_revenue"],
                     "true_claim_cost": c["true_claim_cost"],
                     "steps": int(np.ceil(abs(F - 1) / biz["max_step"] - 1e-9))})
    return {"table": pd.DataFrame(rows), "curve": curve}


# --- personalisation, evaluated off-policy --------------------------------------------------

def ab_outcomes(offers, claims, cfg):
    """Realised profit per A/B offer, with the probability of the waiver factor it was shown."""
    a = offers.loc[offers["arm"] != "none"].merge(claims[["session_id", "cost", "covered"]], on="session_id", how="left")
    L = a["length"].to_numpy()
    covered_cost = np.where(a["covered"].astype("boolean").fillna(False).to_numpy(bool), a["cost"].fillna(0), 0.0)
    other = sum(a[f"take_{x}"].to_numpy() * a[f"price_{x}"].to_numpy() * (L if x != "fuel" else 1) for x in OTHER)
    y = a["booked"].to_numpy() * (cfg["business"]["base_margin"] * a["base_rate"].to_numpy() * L
                                  + a["take_ldw"].to_numpy() * a["price_ldw"].to_numpy() * L - covered_cost + other)
    F = a["factor_ldw"].to_numpy()
    k = len(cfg["experiment"]["factors"])
    prop = np.where(np.isclose(F, 1.0), 0.5, 0.5 / k)
    g = np.where(a["corporate_code"] | (a["lead_days"] <= 7), "short_or_corp", "long")
    return a.assign(y=y, F=F, prop=prop, group=g)


def ipw_value(ab, policy):
    chosen = np.asarray(policy(ab), float)
    z = np.isclose(ab["F"].to_numpy(), chosen) * ab["y"].to_numpy() / ab["prop"].to_numpy()
    return {"value": float(z.mean()), "se": float(z.std(ddof=1) / np.sqrt(len(z)))}


def personalise(offers, claims, sessions, truth, claims_truth, cfg, split="2025-10-01"):
    """Pick a waiver factor per traveller group on the first months of the test, judge it on the rest.

    Only factors that were tested are allowed, so the value can be estimated by inverse
    propensity weighting without a model. Groups come from lead time and corporate code only.
    """
    ab = ab_outcomes(offers, claims, cfg)
    sd = pd.to_datetime(ab["search_date"])
    train, test = ab.loc[sd < pd.Timestamp(split)], ab.loc[sd >= pd.Timestamp(split)].reset_index(drop=True)
    levels = sorted(set(cfg["experiment"]["factors"]) | {1.0})
    single = max(levels, key=lambda f: ipw_value(train, lambda d: np.full(len(d), f))["value"])
    per = {g: max(levels, key=lambda f: ipw_value(train.loc[train["group"] == g], lambda d: np.full(len(d), f))["value"])
           for g in sorted(train["group"].unique())}
    pols = {"Fixed price": lambda d: np.ones(len(d)), f"One price for all ({single:.2f})": lambda d: np.full(len(d), single),
            "One price per group (" + ", ".join(f"{g} {f:.2f}" for g, f in per.items()) + ")": lambda d: d["group"].map(per).to_numpy()}
    test_rows = _rows(offers.loc[offers["session_id"].isin(test["session_id"])])
    _, tru, r = profit_models(offers, claims, sessions, truth, claims_truth, cfg, rows=test_rows)
    grp = np.where(r["corporate_code"] | (r["lead_days"] <= 7), "short_or_corp", "long")
    out = []
    for name, fn in pols.items():
        v = ipw_value(test, fn)
        out.append({"policy": name, "ipw_value": v["value"], "ipw_se": v["se"],
                    "true_value": float(tru(fn(pd.DataFrame({"group": grp}))).get("profit").mean())})
    audit = pd.DataFrame({"kind": r["kind"], "region": r["region"], "group": grp})
    audit["factor"] = audit["group"].map(per)
    return {"table": pd.DataFrame(out), "per_group": per, "single": single,
            "audit_kind": audit.groupby("kind").agg(short_or_corp=("group", lambda x: (x == "short_or_corp").mean()),
                                                     mean_factor=("factor", "mean")).reset_index(),
            "audit_region": audit.groupby("region")["factor"].mean().rename("mean_factor").reset_index()}


# --- forecast of the take rate ---------------------------------------------------------------

def forecast_backtest(offers, train_end="2024-12-31", horizons=range(1, 9), addon="ldw"):
    """Weekly take rate by pickup week, forecast 1 to 8 weeks ahead from what is known at the origin."""
    b = offers.loc[offers["booked"]]
    pk, sr = pd.to_datetime(b["pickup_date"]), pd.to_datetime(b["search_date"])
    t0 = pk.min().to_period("W").start_time
    wp = ((pk - t0).dt.days // 7).to_numpy()
    ws = ((sr - t0).dt.days // 7).to_numpy()
    y = b[f"take_{addon}"].to_numpy(float)
    W = wp.max() + 1
    n = np.bincount(wp, minlength=W).astype(float)
    take = np.bincount(wp, y, W) / np.maximum(n, 1)
    lag = np.clip(wp - ws, 0, 60)
    cn = np.zeros((W, 61)); ck = np.zeros((W, 61))
    np.add.at(cn, (wp, lag), 1); np.add.at(ck, (wp, lag), y)
    cn, ck = cn[:, ::-1].cumsum(1)[:, ::-1], ck[:, ::-1].cumsum(1)[:, ::-1]  # on hand with lag >= h
    rows = []
    for h in horizons:
        for t in range(52 + h + 8, W - 1):
            o = t - h
            last8 = take[o - 7:o + 1].mean()
            ly8 = take[o - 52 - 7:o - 52 + 1].mean()
            nb = cn[t, h]
            rows.append({"t": t, "h": h, "y": take[t], "last8": last8, "ly": take[t - 52], "ly_rescaled": take[t - 52] * last8 / ly8,
                         "onhand_take": ck[t, h] / nb if nb else last8, "onhand_ratio": nb / n[o - 7:o + 1].mean(),
                         "woy": t % 52, "date": t0 + pd.Timedelta(weeks=int(t))})
    d = pd.DataFrame(rows)
    tr, te = d.loc[d["date"] <= pd.Timestamp(train_end)], d.loc[d["date"] > pd.Timestamp(train_end) + pd.Timedelta(weeks=8)]
    feats = ["last8", "ly", "ly_rescaled", "onhand_take", "onhand_ratio", "woy", "h"]
    gb = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=10, random_state=0).fit(tr[feats], tr["y"])
    preds = {"Last 8 weeks": te["last8"], "Last year, rescaled": te["ly_rescaled"],
             "Boosting with bookings on hand": pd.Series(gb.predict(te[feats]), index=te.index)}
    out = []
    for name, p in preds.items():
        out.append({"model": name, "wape": float((te["y"] - p).abs().sum() / te["y"].sum()), "n": len(te)})
        for h, g in te.groupby("h"):
            out.append({"model": name, "h": h, "wape": float((g["y"] - p.loc[g.index]).abs().sum() / g["y"].sum()), "n": len(g)})
    return pd.DataFrame(out)


# --- booking pace ----------------------------------------------------------------------------

PACE_SQL = """
WITH b AS (
  SELECT CAST(pickup_date AS DATE) AS p, date_diff('day', CAST(search_date AS DATE), CAST(pickup_date AS DATE)) AS lead
  FROM bookings),
d AS (
  SELECT p, count(*) FILTER (WHERE lead >= {k}) AS onhand, count(*) AS final FROM b GROUP BY p),
e AS (
  SELECT p, onhand, final,
         AVG(onhand) OVER (PARTITION BY dayofweek(p) ORDER BY p ROWS BETWEEN 8 PRECEDING AND 1 PRECEDING) AS base8,
         COUNT(onhand) OVER (PARTITION BY dayofweek(p) ORDER BY p ROWS BETWEEN 8 PRECEDING AND 1 PRECEDING) AS base8_n,
         SUM(final) OVER (ORDER BY p ROWS BETWEEN 70 PRECEDING AND 15 PRECEDING) AS trail,
         COUNT(final) OVER (ORDER BY p ROWS BETWEEN 70 PRECEDING AND 15 PRECEDING) AS trail_n
  FROM d)
SELECT e.p AS pickup_date, e.onhand, e.final, e.base8,
       CASE WHEN e.base8_n = 8 AND ly.base8_n = 8 THEN e.base8 * ly.onhand / ly.base8 END AS expected,
       CASE WHEN e.trail_n = 56 AND ly.trail_n = 56 THEN ly.final * e.trail / ly.trail END AS history_forecast
FROM e LEFT JOIN e AS ly ON ly.p = e.p - INTERVAL 364 DAY
ORDER BY e.p
"""


def pace(offers, lead=14):
    """Bookings on hand `lead` days before pickup against the same weekday's recent pace, adjusted by
    last year's shape for that date. Also a history-only forecast of final bookings for comparison."""
    bookings = offers.loc[offers["booked"], ["pickup_date", "search_date"]]
    con = duckdb.connect()
    con.register("bookings", bookings)
    d = con.execute(PACE_SQL.format(k=int(lead))).df()
    d["pickup_date"] = pd.to_datetime(d["pickup_date"])
    d["ratio"] = d["onhand"] / d["expected"]
    d["lead"] = lead
    return d


def alarms(p, ratio=1.25, run=3):
    """Alarm on the pickup day where `run` consecutive pickup days exceed `ratio`; dated when it is seen."""
    flag = (p["ratio"] > ratio).to_numpy()
    streak = np.zeros(len(flag), int)
    for i, f in enumerate(flag):
        streak[i] = streak[i - 1] + 1 if f and i else int(f)
    hit = p.loc[streak == run].copy()
    hit["alarm_date"] = hit["pickup_date"] - pd.to_timedelta(hit["lead"], unit="D")
    return hit[["pickup_date", "alarm_date", "ratio"]].reset_index(drop=True)
