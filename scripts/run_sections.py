"""Run sections 5.1 and 5.2 on the full synthetic world and write results/*.json for the app.

Usage: python scripts/run_sections.py [data_dir]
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
from anc import thin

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
    cells = I.to_cells(b.assign(lx=b["lx"].round(3)), ["store_id", "car_class", "lx"], "take_ldw")
    diag = {"offers_pre": len(b), "store_class_cells": int(distinct.size),
            "cells_with_one_ldw_price": int((distinct == 1).sum()),
            "distinct_ratio_cells": len(cells), "ratio_p10_p50_p90": list(np.exp(b["lx"]).quantile([0.1, 0.5, 0.9]))}

    board = []
    for a in ADDONS:
        tr = {"pre": E.true_elasticity(s, t, a, mask=pre), "ab": E.true_elasticity(s, t, a, mask=ab),
              "unpriced": E.true_elasticity(s, t, a, mask=unpriced)}
        rows = []
        if I.BASIS[a] != "absolute":
            rows.append((I.naive(of, a), tr["pre"], "Naive regression on history"))
        if I.BASIS[a] == "ratio":
            rows.append((I.rd(of, a), tr["unpriced"], "Discontinuity at utilisation steps"))
            rows.append((I.iv(of, o["calendar"], a), tr["pre"], "Instrument: rental price index"))
            rows.append((I.iv(of, o["calendar"], a, exclude=SHOCK_QUARTER), tr["pre"],
                         "Instrument: rental price index, without spring 2024"))
            rows.append((I.iv(of, o["calendar"], a, "region_rate", o["store_days"], o["stores"]), tr["pre"],
                         "Instrument: other stores' rates in the region"))
        for kw, label in (({}, "A/B test"), ({"cuped": True}, "A/B test with CUPED"),
                          ({"adjust": True}, "A/B test with covariates")):
            rows.append((I.experiment(of, a, **kw), tr["ab"], label))
        for r, truth, label in rows:
            board.append({"addon": a, "method": label, "estimate": r["elasticity"], "se": r["se"], "truth": truth,
                          "first_stage_F": r.get("first_stage_F"), "n": r["n"]})

    rd = I.rd(of, "ldw")
    plain, adj = I.experiment(of, "ldw"), I.experiment(of, "ldw", adjust=True)
    ab_days = (pd.to_datetime(of.loc[of["arm"] != "none", "search_date"]).agg(["min", "max"]))
    days = (ab_days["max"] - ab_days["min"]).days + 1
    power = {"days": days, "se_plain": plain["se"], "se_adjusted": adj["se"],
             "variance_saved": 1 - (adj["se"] / plain["se"]) ** 2,
             "mde_plain": I.mde(plain["se"]), "mde_adjusted": I.mde(adj["se"]),
             "days_for_se_0_1": days * (plain["se"] / 0.1) ** 2}
    bands = {"rd_bandwidths": [{"h": h, **{k: v for k, v in I.rd(of, "ldw", h=h).items() if k in ("elasticity", "se")}}
                               for h in (0.03, 0.05, 0.08)]}
    return {"diagnosis": diag, "scoreboard": board,
            "ratio_bins": {a: records(I.ratio_bins(of, a)) for a in ("ldw", "rsa")},
            "negative_control": records(I.negative_control(of, ["ldw", "sli", "fuel", "rsa", "seat"]).reset_index(names="addon")),
            "rd_parts": records(rd["parts"]), "rd_balance": records(I.rd_balance(of)), **bands, "power": power}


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


def main(data_dir):
    d = Path(data_dir)
    s = pd.read_parquet(d / "truth" / "sessions.parquet")
    t = pd.read_parquet(d / "truth" / "truth.parquet")
    o = {k: pd.read_parquet(d / "observed" / f"{k}.parquet") for k in ("offers", "calendar", "store_days", "stores")}
    OUT.mkdir(exist_ok=True)
    for name, fn in (("s51", section_51), ("s52", section_52)):
        res = r3(fn(s, t, o))
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(name, "written")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
