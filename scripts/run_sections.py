"""Run sections 5.1 to 6 on the full synthetic world and write results/*.json for the app.

Usage: python -m scripts.run_sections [data_dir] [coverage_reps] [only, e.g. s53,s54]
The data dir is what `python -m anc.world <dir>` wrote (truth/ and observed/).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from anc import estimands as E
from anc import identify as I
from anc import business as Bz
from anc import extrapolate as X
from anc import missing as M
from anc import thin, world

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
ADDONS = ["ldw", "sli", "fuel", "rsa"]
SHOCK_QUARTER = ("2024-04-01", "2024-06-30")


def r3(x):
    if isinstance(x, dict):
        return {k: r3(v) for k, v in x.items() if not isinstance(v, pd.DataFrame)}
    if isinstance(x, (list, tuple)):
        return [r3(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def records(df):
    return r3(df.to_dict(orient="records"))


def section_51(s, t, o):
    of = o["offers"]
    booked = s["booked"]
    pre, ab = booked & (s["arm"] == "none"), booked & (s["arm"] != "none")
    unpriced = booked & (s["arm"] != "treatment")

    b = I._booked(of, "none")
    distinct = b.groupby("cell")["price_ldw"].nunique()
    b["lx"] = I.log_index(b, "ldw", "ratio")
    br = b.assign(lx=b["lx"].round(3))
    cells = I.to_cells(br, ["store_id", "car_class", "lx"], "take_ldw")
    by_row = I.logit(br.assign(y=br["take_ldw"].astype(float)), "y", ["lx"])
    by_cell = I.logit(I.to_cells(br, ["lx"], "take_ldw"), "k", ["lx"], n="n")
    diag = {"offers_pre": len(b), "store_class_cells": int(distinct.size),
            "cells_with_one_ldw_price": int((distinct == 1).sum()),
            "distinct_ratio_cells": len(cells), "ratio_p10_p50_p90": list(np.exp(b["lx"]).quantile([0.1, 0.5, 0.9])),
            "logit_rows_vs_cells": {"rows": len(br), "cells": int(br["lx"].nunique()),
                                    "slope_rows": float(by_row["params"][1]), "slope_cells": float(by_cell["params"][1]),
                                    "se_rows": float(by_row["bse"][1]), "se_cells": float(by_cell["bse"][1])}}

    h = 0.05
    near = unpriced & pd.concat([(s["util_forecast"] - c).abs() < h for c in I.STEPS], axis=1).any(axis=1)
    pk = pd.to_datetime(s["pickup_date"])
    pre_no_shock = pre & ~pk.between(*SHOCK_QUARTER)
    board = []
    for a in ADDONS:
        tr = {"pre": E.true_elasticity(s, t, a, mask=pre), "ab": E.true_elasticity(s, t, a, mask=ab),
              "near_steps": E.true_elasticity(s, t, a, mask=near),
              "pre_no_shock": E.true_elasticity(s, t, a, mask=pre_no_shock)}
        rows = []
        if I.BASIS[a] != "absolute":
            rows.append((I.naive(of, a), tr["pre"], "Naive regression on history"))
        if I.BASIS[a] == "ratio":
            rows.append((I.rd(of, a, h=h), tr["near_steps"], "Discontinuity at utilisation steps"))
            rows.append((I.rd(of, a, h=h, controls=True), tr["near_steps"],
                         "Discontinuity, with customer controls"))
            rows.append((I.iv(of, o["calendar"], a), tr["pre"], "Instrument: rental price index"))
            rows.append((I.iv(of, o["calendar"], a, exclude=SHOCK_QUARTER), tr["pre_no_shock"],
                         "Instrument: rental price index, without spring 2024"))
            rows.append((I.iv(of, o["calendar"], a, "region_rate", o["store_days"], o["stores"]), tr["pre"],
                         "Instrument: other stores' rates in the region"))
        for kw, label in (({}, "A/B test"), ({"cuped": True}, "A/B test with CUPED"),
                          ({"adjust": True}, "A/B test with covariates")):
            rows.append((I.experiment(of, a, **kw), tr["ab"], label))
        for r, truth, label in rows:
            board.append({"addon": a, "method": label, "estimate": r["elasticity"], "se": r["se"], "truth": truth,
                          "first_stage_F": r.get("first_stage_F"), "n": r["n"]})

    rd = I.rd(of, "ldw", h=h)
    # How much of the take jump at each step is the customer mix, not the price: remove the
    # step's causal effect from the true take probabilities and measure the jump that is left.
    u = s.loc[unpriced]
    p, sl = u["p_ldw"].to_numpy(), E.true_slopes(u, t, "ldw")
    p_cf = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + sl * np.log(u["step_mult"].to_numpy()))))
    rd_mix = []
    for c in I.STEPS:
        total = I.rd_jump(u["util_forecast"], p, c, h)["jump"]
        mix = I.rd_jump(u["util_forecast"], p_cf, c, h)["jump"]
        rd_mix.append({"cutoff": c, "jump_expected_take": total, "jump_from_mix": mix, "mix_share": mix / total})
    plain, adj = I.experiment(of, "ldw"), I.experiment(of, "ldw", adjust=True)
    cup = I.experiment(of, "ldw", cuped=True)
    ab_days = (pd.to_datetime(of.loc[of["arm"] != "none", "search_date"]).agg(["min", "max"]))
    days = (ab_days["max"] - ab_days["min"]).days + 1
    power = {"days": days, "se_plain": plain["se"], "se_adjusted": adj["se"],
             "variance_saved": 1 - (adj["se"] / plain["se"]) ** 2,
             "variance_saved_cuped_only": 1 - (cup["se"] / plain["se"]) ** 2,
             "mde_plain": I.mde(plain["se"]), "mde_adjusted": I.mde(adj["se"]),
             "days_for_se_0_1": days * (plain["se"] / 0.1) ** 2}
    bands = {"rd_bandwidths": [{"h": h, **{k: v for k, v in I.rd(of, "ldw", h=h).items() if k in ("elasticity", "se")}}
                               for h in (0.03, 0.05, 0.08)]}
    return {"diagnosis": diag, "scoreboard": board,
            "ratio_bins": {a: records(I.ratio_bins(of, a)) for a in ("ldw", "rsa")},
            "negative_control": records(I.negative_control(of, ["ldw", "sli", "fuel", "rsa", "seat"]).reset_index(names="addon")),
            "rd_parts": records(rd["parts"]), "rd_balance": records(I.rd_balance(of)), "rd_mix": r3(rd_mix),
            **bands, "power": power}


def section_52(s, t, o):
    of, st = o["offers"], o["stores"]
    ab = s["booked"] & (s["arm"] != "none")
    truth = E.true_elasticity(s, t, "ldw", mask=ab, by="store_id")
    groups = thin.store_groups(of, st)
    est = thin.store_estimates(of, "ldw").merge(groups[["store_id", "region", "kind", "size", "cluster", "volume"]], on="store_id")
    sh = thin.shrink(est, "region")
    est = est.merge(sh[["store_id", "post"]], on="store_id", how="left")
    est["truth"] = est["store_id"].map(truth)
    months = (pd.to_datetime(of.loc[of["arm"] != "none", "search_date"]).dt.to_period("M").nunique())
    spread = float(truth.std())
    est["months_for_se_at_spread"] = months * (est["se"] / spread) ** 2
    priors = {"prior -0.5, sd 0.1": (-0.5, 0.1), "prior -1.5, sd 0.1": (-1.5, 0.1), "prior -0.7, sd 0.3": (-0.7, 0.3)}
    board = thin.scoreboard(of, st, truth, "ldw", priors=priors)
    monthly = of.loc[of["booked"]].assign(m=pd.to_datetime(of["pickup_date"]).dt.to_period("M")).groupby(["store_id", "m"]).size()
    med = monthly.groupby("store_id").median()
    return {"diagnosis": {"stores": len(med), "stores_under_50_bookings_month": int((med < 50).sum()),
                          "median_bookings_month": float(med.median()), "true_store_spread_sd": spread,
                          "ab_months": int(months), "store_se_median": float(est["se"].median()),
                          "hierarchy": {k: float(v) for k, v in sh.attrs.items()}},
            "stores": records(est[["store_id", "region", "kind", "size", "volume", "n", "est", "se", "post", "truth",
                                   "months_for_se_at_spread"]]),
            "scoreboard": records(board),
            "models": records(thin.compare_models(of, st, "ldw", split="2025-10-01")),
            "forecast": records(thin.demand_forecast(of, o["store_days"], st, split="2025-01-01"))}


COVERAGE_WORLD = dict(start="2025-01-01", end="2025-12-31", stores=dict(regions=6, airport=16, downtown=8),
                      experiment=dict(start="2025-07-01"), logging=dict(full_from="2025-03-01"))


def section_53(s, t, o, cfg):
    of = o["offers"]
    full_from = pd.Timestamp(cfg["logging"]["full_from"])
    slope_true = cfg["abandon"]["slope"]
    pre = s["reached_addons"] & (s["search_date"] < full_from)
    ab = s["reached_addons"] & (s["arm"] != "none")
    imp = M.impute_pre(of, m=50, seed=7)
    fit = M.abandon_model(of)
    truth_rate = float(s.loc[pre, "abandoned"].mean())
    rate_board = [
        {"method": "Ignore the gap (bookings are all offers)", "estimate": imp["ignore"], "se": None},
        {"method": "Carry over the logged months' rate", "estimate": imp["carry_over"], "se": None},
        {"method": "Weighting by the abandonment model, multiple imputation", "estimate": imp["estimate"], "se": imp["se_total"]},
    ]
    for r in rate_board:
        r["truth"] = truth_rate
    sold = [{"addon": a, "ignore": v["ignore"], "weighted": v["weighted"],
             "truth": float((s.loc[pre, "booked"] & s.loc[pre, f"take_{a}"]).mean())} for a, v in imp["sold_per_offer"].items()]
    lee = {}
    for a in ("ldw", "sli", "rsa"):
        b = M.lee_ab(of, a)
        # Lee's target: customers who book at the higher price (they would also book at the lower
        # one). By randomisation they look like the treated bookers, so take those and move each
        # back to the control price.
        hi = s.loc[s["booked"] & (s["arm"] == "treatment") & (s[f"factor_{a}"] >= 1.05)]
        p, sl = hi[f"p_{a}"].to_numpy(), E.true_slopes(hi, t, a)
        lo_p = 1 / (1 + np.exp(-(np.log(p / (1 - p)) - sl * np.log(hi[f"factor_{a}"].to_numpy()))))
        lee[a] = {**b, "truth_always_booked": float((p - lo_p).mean())}
    elastic = []
    for a in ("ldw", "sli", "rsa", "fuel"):
        take_only = I.experiment(of, a)
        per_offer = M.per_offer_ab(of, a)
        booking = M.per_offer_ab(of, a, outcome="booked")
        elastic.append({"addon": a, "take_only": take_only["elasticity"], "take_only_se": take_only["se"],
                        "per_offer": per_offer["elasticity"], "per_offer_se": per_offer["se"],
                        "bookings": booking["elasticity"], "bookings_se": booking["se"],
                        "truth_take_only": E.true_elasticity(s, t, a, mask=s["booked"] & ab),
                        "truth_per_offer": E.true_total_elasticity(s, t, a, slope_true, mask=ab)})
    return {"mechanism": M.mechanism(of), "abandon_model": {"slope": fit["slope"], "se": fit["slope_se"], "truth": slope_true,
                                                           "n": fit["n"], "rate": fit["rate"]},
            "pre_rate": rate_board, "bounds": M.bounds_pre(of), "sold_per_offer": sold, "lee": lee,
            "elasticity": elastic, "logging_value": records(M.logging_value(of))}


def section_54(s, t, o, cfg, coverage_reps=0):
    of = o["offers"]
    shares = cfg["universe"]["offer_share"]
    ab = s["booked"] & (s["arm"] != "none")
    u = X.universe(of, "ldw", shares, b=300, seed=3)
    out = {"universe": {"shares": shares, "sample_mix": u["sample_mix"],
                        "truth_sample": X.universe_truth(s, t, "ldw", u["sample_mix"], mask=ab),
                        "truth_universe": X.universe_truth(s, t, "ldw", shares, mask=ab),
                        "truth_by_kind": {k: X.universe_truth(s, t, "ldw", {k: 1.0}, mask=ab) for k in ("airport", "downtown")},
                        "plain": u["plain"], "raked": u["raked"], "mrp": u["mrp"], "cells": records(u["cells"])},
           "out_of_range": {a: records(X.out_of_range(of, s, t, a)) for a in ("ldw", "rsa")}}
    pre = I._booked(of, "none")
    pre["y"] = pre["take_ldw"].astype(float)
    pre["store_week"] = pre["store_id"] + "|" + pd.to_datetime(pre["pickup_date"]).dt.strftime("%G-%V")
    out["bootstrap_full_world"] = {name: X.boot(pre, "y", None, col, b=300, seed=5) for name, col in X.CLUSTERS.items()}
    if coverage_reps:
        cov = X.coverage(COVERAGE_WORLD, reps=coverage_reps, b=200)
        summ = cov.groupby(["stat", "cluster"]).agg(covers_world=("covers_world", "mean"), covers_process=("covers_process", "mean"),
                                                    mean_se=("se", "mean"), sd_estimate=("est", "std")).reset_index()
        out["coverage"] = {"reps": coverage_reps, "world": COVERAGE_WORLD, "table": records(summ)}
    return out


def section_6(s, t, o, cfg, claims_truth):
    of, cl = o["offers"], o["claims"]
    shock = cfg["demand"]["shock"]
    m = Bz.claim_model(of, cl)
    names = cfg["classes"]["names"]
    sev_true = dict(zip(names, np.array(cfg["classes"]["car_value"]) * cfg["claims"]["severity_share"]))
    b = of.loc[of["booked"]]
    rm = Bz.true_region_mult(s, claims_truth, cfg)
    tc, ec = Bz.true_cost(b, cfg, rm), Bz.expected_cost(m, b)
    cost = pd.DataFrame({"car_class": b["car_class"].astype(str).to_numpy(), "est": ec, "truth": tc,
                         "per_day_est": ec / b["length"].to_numpy(), "ldw_per_day": b["price_ldw"].to_numpy()})
    cost = cost.groupby("car_class").mean().reset_index()
    cost["severity_est"] = cost["car_class"].map(m["severity_by_class"])
    cost["severity_truth"] = cost["car_class"].map(sev_true)
    pol = Bz.policies(of, cl, s, t, claims_truth, cfg)
    pers = Bz.personalise(of, cl, s, t, claims_truth, cfg)
    pace = Bz.pace(of, lead=14)
    al = Bz.alarms(pace)
    sh0, sh1 = pd.Timestamp(shock["start"]), pd.Timestamp(shock["end"])
    in_shock = al["pickup_date"].between(sh0, sh1)
    near = al["pickup_date"].between(sh0 - pd.Timedelta(days=7), sh1 + pd.Timedelta(days=7))
    pv = pace.dropna(subset=["expected", "history_forecast"])
    win = pv["pickup_date"].between(sh0, sh1)
    echo = pv["pickup_date"].between(sh0 + pd.DateOffset(years=1), sh1 + pd.DateOffset(years=1))
    wape = lambda d: float((d["final"] - d["history_forecast"]).abs().sum() / d["final"].sum())
    fc = Bz.forecast_backtest(of)
    return {"claims": {"by_class": records(cost)},
            "policies": records(pol["table"]), "profit_curve": records(pol["curve"]),
            "personalise": {"table": records(pers["table"]), "per_group": pers["per_group"], "single": pers["single"],
                            "audit_kind": records(pers["audit_kind"]), "audit_region": records(pers["audit_region"])},
            "forecast": records(fc),
            "pace": {"lead": 14, "first_alarm_in_shock": str(al.loc[in_shock, "alarm_date"].min().date()) if in_shock.any() else None,
                     "first_alarm_pickup": str(al.loc[in_shock, "pickup_date"].min().date()) if in_shock.any() else None,
                     "shock_start": shock["start"], "false_alarms": int((~near).sum()),
                     "false_alarm_dates": [str(d.date()) for d in al.loc[~near, "pickup_date"]],
                     "history_wape_shock": wape(pv.loc[win]), "history_wape_other": wape(pv.loc[~win & ~echo]),
                     "history_wape_echo_next_year": wape(pv.loc[echo]),
                     "series": records(pv.assign(pickup_date=pv["pickup_date"].dt.strftime("%Y-%m-%d"))[
                         ["pickup_date", "onhand", "expected", "final", "history_forecast", "ratio"]])}}


def main(data_dir, coverage_reps=0, only=None):
    d = Path(data_dir)
    s = pd.read_parquet(d / "truth" / "sessions.parquet")
    t = pd.read_parquet(d / "truth" / "truth.parquet")
    o = {k: pd.read_parquet(d / "observed" / f"{k}.parquet") for k in ("offers", "calendar", "store_days", "stores", "claims")}
    OUT.mkdir(exist_ok=True)
    cfg = world.load_config()
    jobs = (("s51", lambda: section_51(s, t, o)), ("s52", lambda: section_52(s, t, o)),
            ("s53", lambda: section_53(s, t, o, cfg)), ("s54", lambda: section_54(s, t, o, cfg, coverage_reps)),
            ("s6", lambda: section_6(s, t, o, cfg, pd.read_parquet(d / "truth" / "claims.parquet"))))
    for name, fn in jobs:
        if only and name not in only:
            continue
        res = r3(fn())
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(name, "written")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data", int(sys.argv[2]) if len(sys.argv) > 2 else 0,
         set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None)
