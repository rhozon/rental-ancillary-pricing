"""Synthetic car-rental world with a known truth.

Searches arrive at stores, customers choose a car class or leave, see the add-on screen,
may abandon, book, take add-ons and sometimes file a damage claim. Add-on prices stay fixed
until an A/B test starts; before a set date only completed bookings were kept. Every
parameter lives in configs/world.yaml.
"""
from __future__ import annotations

import copy
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from anc import public

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "world.yaml"
SEGMENTS = ("business", "leisure")


def _merge(base, extra):
    out = copy.deepcopy(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path=CONFIG, **overrides):
    with open(path, encoding="utf-8") as f:
        return _merge(yaml.safe_load(f), overrides)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _x(addon, price, base_rate, fuel_value):
    basis = addon["basis"]
    if basis == "ratio":
        return np.asarray(price) / np.asarray(base_rate)
    if basis == "fuel":
        return np.asarray(price) / np.asarray(fuel_value)
    return np.asarray(price, dtype=float)


def take_prob(addon, segment, price, base_rate, fuel_value, intercept=0.0, slope_mult=1.0, z=0.0, kappa=0.0):
    """Probability that a customer who reached the add-on screen takes the add-on (given need)."""
    seg = np.asarray(segment)
    a = np.where(seg == "business", addon["a"]["business"], addon["a"]["leisure"])
    b = np.where(seg == "business", addon["slope"]["business"], addon["slope"]["leisure"]) * slope_mult
    x = _x(addon, price, base_rate, fuel_value)
    p = sigmoid(a + intercept + kappa * np.asarray(z) + b * np.log(x / addon["ref"]))
    return float(p) if np.ndim(p) == 0 else p


def us_holidays(years):
    out = []
    for y in years:
        out += [date(y, 1, 1), date(y, 7, 4), date(y, 12, 25)]
        nov = [date(y, 11, d) for d in range(1, 31) if date(y, 11, d).weekday() == 3]
        may = [date(y, 5, d) for d in range(1, 32) if date(y, 5, d).weekday() == 0]
        sep = [date(y, 9, d) for d in range(1, 31) if date(y, 9, d).weekday() == 0]
        out += [nov[3], may[-1], sep[0]]
    return out


def _calendar(cfg, rng):
    days = pd.date_range(cfg["start"], cfg["end"], freq="D")
    dem = cfg["demand"]
    hol = set(us_holidays(range(days[0].year, days[-1].year + 1)))
    near = {h + timedelta(k) for h in hol for k in (-2, -1, 1, 2)}
    d = [x.date() for x in days]
    hmult = np.array([dem["holiday"] if x in hol else dem["holiday_window"] if x in near else 1.0 for x in d])
    sh = dem["shock"]
    shock = ((days >= sh["start"]) & (days <= sh["end"])).astype(float)
    months = pd.period_range(days[0], days[-1], freq="M")
    t = np.arange(len(months)) / 12.0
    m = cfg["market"]
    ar = np.cumsum(rng.normal(0, m["ar_sd"], len(months)))
    mi = 1 + m["trend_per_year"] * t + m["season_amp"] * np.sin(2 * np.pi * (months.month - 1) / 12) + ar
    market = pd.Series(mi, index=months)[days.to_period("M")].to_numpy()
    weeks = pd.period_range(days[0], days[-1], freq="W")
    g = cfg["gas"]
    gas_w = g["level"] + g["season_amp"] * np.sin(2 * np.pi * (weeks.week - 14) / 52) + np.cumsum(rng.normal(0, g["walk_sd"], len(weeks)))
    gas = np.clip(pd.Series(gas_w, index=weeks)[days.to_period("W")].to_numpy(), g["floor"], g["cap"])
    demand_mult = np.array(dem["month"])[days.month - 1] * np.array(dem["dow"])[days.dayofweek] * hmult
    if cfg.get("calibration", {}).get("public"):
        pub = public.load()["daily"].set_index("date").reindex(days)
        if pub.isna().any().any():
            raise ValueError(f"public series do not cover {cfg['start']} to {cfg['end']}")
        demand_mult = pub["tsa_mult"].to_numpy()
        market = pub["market_index"].to_numpy()
        gas = pub["gas_price"].to_numpy()
    return pd.DataFrame({
        "date": days, "dow": days.dayofweek, "month": days.month,
        "demand_mult": demand_mult,
        "holiday": hmult > 1, "shock": shock, "market_index": market, "gas_price": gas,
    })


def _stores(cfg, rng):
    st = cfg["stores"]
    n_a, n_d = st["airport"], st["downtown"]
    kind = np.array(["airport"] * n_a + ["downtown"] * n_d)
    region = rng.permutation(np.arange(n_a + n_d) % st["regions"])
    a, d = st["airport_log_size"], st["downtown_log_size"]
    size = np.exp(np.where(kind == "airport", rng.normal(a["mu"], a["sd"], len(kind)), rng.normal(d["mu"], d["sd"], len(kind))))
    level = np.exp(rng.normal(0, st["level_sd"], len(kind)))
    return pd.DataFrame({"store_id": [f"S{i:02d}" for i in range(len(kind))], "region": [f"R{r:02d}" for r in region],
                         "kind": kind, "size": size, "level": level})


def generate(cfg):
    rng = np.random.default_rng(cfg["seed"])
    cal = _calendar(cfg, rng)
    stores = _stores(cfg, rng)
    S, D = len(stores), len(cal)
    cls = cfg["classes"]
    C = len(cls["names"])
    br = cfg["base_rate"]

    # demand, utilisation forecast and the stepped base-rate rule
    sh = cfg["demand"]["shock"]
    lam = stores["size"].to_numpy()[:, None] * cal["demand_mult"].to_numpy()[None, :] * np.where(cal["shock"].to_numpy() > 0, sh["demand"], 1.0)[None, :]
    bad = np.zeros((S, D), dtype=bool)
    calib = cfg.get("calibration", {})
    if calib.get("public"):
        wx = public.load()["weather"].pivot(index="region", columns="date", values="bad_weather")
        bad = wx.reindex(columns=cal["date"]).loc[stores["region"]].to_numpy().astype(bool)
        lam = lam * np.where(bad, calib.get("weather_mult", 1.0), 1.0)
    cap = np.quantile(lam, cfg["stores"]["capacity_quantile"], axis=1) / cfg["stores"]["capacity_util"]
    util = lam / cap[:, None] * np.exp(rng.normal(0, br["util_noise_sd"], (S, D)))
    step = np.ones((S, D))
    for thr, mult in br["steps"]:
        step[util >= thr] = mult
    loglam = np.log(lam)
    demand_z = (loglam - loglam.mean(1, keepdims=True)) / loglam.std(1, keepdims=True)
    weekend = np.where(cal["dow"].to_numpy() >= 4, br["weekend"], 1.0)
    common = br["reference"] * stores["level"].to_numpy()[:, None] * cal["market_index"].to_numpy()[None, :] * step * weekend[None, :]
    common = common * np.exp(rng.normal(0, br["noise_sd"], (S, D)))
    rate = common[:, :, None] * np.array(cls["rate_mult"])[None, None, :]

    store_days = pd.DataFrame({
        "store_id": np.repeat(stores["store_id"].to_numpy(), D), "date": np.tile(cal["date"].to_numpy(), S),
        "lam": lam.ravel(), "util_forecast": util.ravel(), "step_mult": step.ravel(), "demand_z": demand_z.ravel(),
        "shock": np.tile(cal["shock"].to_numpy(), S), "bad_weather": bad.ravel(),
        "base_rate_economy": rate[:, :, 0].ravel(),
    })

    # searches
    n = rng.poisson(lam)
    si, di = np.nonzero(n)
    reps = n[si, di]
    si, di = np.repeat(si, reps), np.repeat(di, reps)
    N = len(si)
    sg = cfg["segments"]
    kind = stores["kind"].to_numpy()[si]
    p_bus = np.where(kind == "airport", sg["business_share"]["airport"], sg["business_share"]["downtown"])
    p_bus = np.clip(p_bus * np.where(cal["dow"].to_numpy()[di] < 5, sg["weekday_mult"], sg["weekend_mult"]), 0, 0.9)
    bus = rng.random(N) < p_bus
    segment = np.where(bus, "business", "leisure")
    corp = rng.random(N) < np.where(bus, sg["corporate_code"]["business"], sg["corporate_code"]["leisure"])
    lead_mean = np.where(bus, sg["lead_mean"]["business"], sg["lead_mean"]["leisure"])
    lead = np.minimum(rng.geometric(1.0 / (lead_mean + 1)) - 1, sg["lead_max"])
    length = np.where(bus, sg["length_min"]["business"] + rng.poisson(sg["length_extra_mean"]["business"], N),
                      sg["length_min"]["leisure"] + rng.poisson(sg["length_extra_mean"]["leisure"], N))
    length = np.minimum(length, sg["length_max"])
    pickup = cal["date"].to_numpy()[di]
    search = pickup - lead.astype("timedelta64[D]")

    # class choice against an outside option anchored on the market rate
    ch = cfg["choice"]
    coef = np.where(bus, ch["price_coef"]["business"], ch["price_coef"]["leisure"])
    U = np.array(cls["alpha"])[None, :] + coef[:, None] * np.log(rate[si, di, :]) + rng.gumbel(size=(N, C))
    U0 = ch["outside"] + coef * np.log(br["reference"] * cal["market_index"].to_numpy()[di]) + rng.gumbel(size=N)
    best = U.argmax(1)
    reached = U[np.arange(N), best] > U0
    car_class = np.where(reached, np.array(cls["names"])[best], None)
    base_rate = np.where(reached, rate[si, di, best], np.nan)
    ci = np.where(reached, best, 0)

    # historical add-on prices: fixed per store and class
    adds = cfg["addons"]
    ae = cfg["addon_effects"]
    regions = stores["region"].to_numpy()
    reg_codes, reg_idx = np.unique(regions, return_inverse=True)
    first = cal["date"] < pd.Timestamp(cfg["start"]) + pd.Timedelta(days=90)
    mean_rate = rate[:, first.to_numpy(), :].mean(1)
    tank = np.array(cls["tank_gal"])
    hist, eff = {}, {}
    for name, a in adds.items():
        noise = np.exp(rng.normal(0, ae["price_noise_sd"], (S, C)))
        if a["basis"] == "ratio":
            v = a["ref"] * mean_rate * noise
        elif a["basis"] == "fuel":
            v = a["ref"] * tank[None, :] * cfg["gas"]["level"] * noise
        else:
            v = a["ref"] * np.repeat(noise[:, :1], C, axis=1)
        hist[name] = np.floor(v) + 0.99
        half = ae["intercept_sd"] / np.sqrt(2)
        inter = rng.normal(0, half, len(reg_codes))[reg_idx] + rng.normal(0, half, S)
        halfb = ae["slope_log_sd"] / np.sqrt(2)
        smult = np.exp(rng.normal(0, halfb, len(reg_codes))[reg_idx] + rng.normal(0, halfb, S))
        eff[name] = (inter, smult)

    # experiment: user-level 50/50 from the start date, independent factor per add-on
    ex = cfg["experiment"]
    in_ab = search >= np.datetime64(ex["start"])
    treat = in_ab & (rng.random(N) < 0.5)
    arm = np.where(in_ab, np.where(treat, "treatment", "control"), "none")
    gas_by_day = pd.Series(cal["gas_price"].to_numpy(), index=cal["date"])
    gas_search = gas_by_day.reindex(pd.DatetimeIndex(search), method="nearest").to_numpy()
    fuel_value = tank[ci] * gas_search
    z = demand_z[si, di]
    shock_wtp = sh["wtp"] * cal["shock"].to_numpy()[di]
    need_seat = rng.random(N) < np.where(bus, sg["child_seat_need"]["business"], sg["child_seat_need"]["leisure"])

    cols = {}
    for name, a in adds.items():
        f = np.where(treat, rng.choice(ex["factors"], N), 1.0)
        price = np.round(hist[name][si, ci] * f, 2)
        inter, smult = eff[name]
        p = take_prob(a, segment, price, np.where(reached, base_rate, 1.0), fuel_value,
                      intercept=inter[si] + shock_wtp, slope_mult=smult[si], z=z, kappa=ae["kappa"])
        if a.get("need"):
            p = p * need_seat
        cols[f"price_{name}"] = np.where(reached, price, np.nan)
        cols[f"factor_{name}"] = f
        cols[f"p_{name}"] = np.where(reached, p, np.nan)

    ab = cfg["abandon"]
    q = (cols["price_ldw"] + cols["price_sli"] + cols["price_rsa"]) / base_rate
    p_ab = np.where(reached, sigmoid(ab["a"] + ab["slope"] * (q - ab["ref"])), 0.0)
    abandoned = reached & (rng.random(N) < p_ab)
    booked = reached & ~abandoned
    for name in adds:
        cols[f"take_{name}"] = booked & (rng.random(N) < np.nan_to_num(cols[f"p_{name}"]))

    sessions = pd.DataFrame({
        "session_id": np.arange(N), "store_id": stores["store_id"].to_numpy()[si], "region": regions[si],
        "kind": kind, "search_date": search, "pickup_date": pickup, "lead_days": lead, "length": length,
        "segment": segment, "corporate_code": corp, "need_seat": need_seat, "demand_z": z,
        "shock": cal["shock"].to_numpy()[di] > 0, "util_forecast": util[si, di], "step_mult": step[si, di],
        "reached_addons": reached, "car_class": car_class, "base_rate": base_rate, "fuel_value": fuel_value,
        "arm": arm, **cols, "p_abandon": p_ab, "abandoned": abandoned, "booked": booked,
    })

    # damage claims for bookings
    cl = cfg["claims"]
    month = cal["month"].to_numpy()[di]
    season = np.where(np.isin(month, [12, 1, 2]), cl["winter_mult"], np.where(np.isin(month, [6, 7, 8]), cl["summer_mult"], 1.0))
    reg_mult = np.exp(rng.normal(0, cl["region_sd"], len(reg_codes)))[reg_idx][si]
    lam_c = np.array(cls["claim_rate"])[ci] * length * season * reg_mult
    nclaims = np.where(booked, rng.poisson(lam_c), 0)
    mean_cost = cl["severity_share"] * np.array(cls["car_value"])[ci]
    k = nclaims > 0
    cost = rng.gamma(cl["severity_shape"] * nclaims[k], mean_cost[k] / cl["severity_shape"])
    claims = pd.DataFrame({"session_id": np.nonzero(k)[0], "n_claims": nclaims[k], "cost": cost,
                           "covered": sessions["take_ldw"].to_numpy()[k], "expected_claims": lam_c[k]})

    # truth for scoring the methods
    rows = []
    for name, a in adds.items():
        inter, smult = eff[name]
        for s in range(S):
            for seg in SEGMENTS:
                slope = a["slope"][seg] * smult[s]
                p_ref = float(sigmoid(a["a"][seg] + inter[s]))
                rows.append({"store_id": stores["store_id"][s], "region": regions[s], "addon": name, "basis": a["basis"],
                             "segment": seg, "intercept": a["a"][seg] + inter[s], "slope": slope, "x_ref": a["ref"],
                             "p_ref": p_ref, "elasticity_ref": slope * (1 - p_ref)})
    truth = pd.DataFrame(rows)
    return {"stores": stores, "calendar": cal, "store_days": store_days, "sessions": sessions,
            "claims": claims, "truth": truth, "hist_prices": hist}


HIDDEN = ["segment", "need_seat", "demand_z", "shock", "p_abandon", "abandoned"]


def observe(w, cfg):
    """What an analyst would see: bookings always, lost searches only after full logging began."""
    s = w["sessions"]
    full = s["search_date"] >= pd.Timestamp(cfg["logging"]["full_from"])
    keep = s["reached_addons"] & (s["booked"] | full)
    drop = HIDDEN + [c for c in s.columns if c.startswith("p_")]
    offers = s.loc[keep].drop(columns=drop).assign(logged_full=full[keep].to_numpy())
    searches = s.loc[full, ["session_id", "store_id", "search_date", "pickup_date", "lead_days", "length",
                            "corporate_code", "car_class", "booked"]]
    cal = w["calendar"][["date", "dow", "holiday", "market_index", "gas_price"]]
    days = w["store_days"][["store_id", "date", "util_forecast", "step_mult", "bad_weather", "base_rate_economy"]]
    claims = w["claims"][["session_id", "n_claims", "cost", "covered"]]
    return {"offers": offers.reset_index(drop=True), "searches": searches.reset_index(drop=True),
            "stores": w["stores"][["store_id", "region", "kind"]], "calendar": cal, "store_days": days, "claims": claims}


def write(out_dir, cfg=None):
    cfg = cfg or load_config()
    out = Path(out_dir)
    w = generate(cfg)
    o = observe(w, cfg)
    for sub, tables in (("truth", w), ("observed", o)):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for k, df in tables.items():
            if isinstance(df, pd.DataFrame):
                df.to_parquet(out / sub / f"{k}.parquet", index=False)
    return w, o


if __name__ == "__main__":
    import sys
    w, o = write(sys.argv[1] if len(sys.argv) > 1 else "data")
    print({k: len(v) for k, v in o.items()})
