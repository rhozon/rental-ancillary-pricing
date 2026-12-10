import hashlib

import numpy as np
import pandas as pd
import pytest

from anc import world

SMALL = dict(start="2025-01-01", end="2025-09-30",
             stores=dict(regions=3, airport=6, downtown=4),
             experiment=dict(start="2025-07-01"), logging=dict(full_from="2025-03-01"))


@pytest.fixture(scope="module")
def cfg():
    return world.load_config(**SMALL)


@pytest.fixture(scope="module")
def w(cfg):
    return world.generate(cfg)


@pytest.fixture(scope="module")
def obs(w, cfg):
    return world.observe(w, cfg)


def digest(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()


def test_same_seed_same_world(cfg, w):
    again = world.generate(cfg)
    for k in ("sessions", "claims", "truth"):
        assert digest(w[k]) == digest(again[k])


def test_other_seed_other_world(cfg, w):
    other = world.generate({**cfg, "seed": cfg["seed"] + 1})
    assert digest(w["sessions"]) != digest(other["sessions"])


def test_addon_prices_constant_before_experiment(w, cfg):
    s = w["sessions"]
    pre = s[(s.search_date < cfg["experiment"]["start"]) & s.reached_addons]
    for a in cfg["addons"]:
        n = pre.groupby(["store_id", "car_class"])[f"price_{a}"].nunique()
        assert (n == 1).all(), a


def test_ratio_varies_although_price_is_fixed(w, cfg):
    s = w["sessions"]
    pre = s[(s.search_date < cfg["experiment"]["start"]) & s.reached_addons]
    ratio = pre.price_ldw / pre.base_rate
    spread = ratio.groupby([pre.store_id, pre.car_class]).agg(lambda x: x.max() / x.min())
    assert spread.median() > 1.15


def test_ratio_addon_depends_on_ratio_only(cfg):
    a = cfg["addons"]["ldw"]
    p1 = world.take_prob(a, "leisure", price=15.0, base_rate=50.0, fuel_value=40.0)
    p2 = world.take_prob(a, "leisure", price=30.0, base_rate=100.0, fuel_value=40.0)
    assert p1 == pytest.approx(p2)


def test_absolute_and_fuel_addons_ignore_the_base_rate(cfg):
    for name in ("rsa", "seat", "fuel"):
        a = cfg["addons"][name]
        p1 = world.take_prob(a, "leisure", price=10.0, base_rate=50.0, fuel_value=40.0)
        p2 = world.take_prob(a, "leisure", price=20.0, base_rate=100.0, fuel_value=40.0)
        assert p1 > p2, name


def test_higher_price_lowers_take(cfg):
    for name, a in cfg["addons"].items():
        for seg in ("business", "leisure"):
            lo = world.take_prob(a, seg, price=10.0, base_rate=60.0, fuel_value=50.0)
            hi = world.take_prob(a, seg, price=12.0, base_rate=60.0, fuel_value=50.0)
            assert hi < lo, (name, seg)


def test_leisure_more_price_sensitive(cfg):
    for name, a in cfg["addons"].items():
        if name == "seat":
            continue
        assert a["slope"]["leisure"] < a["slope"]["business"]


def test_rate_steps_up_at_utilisation_thresholds(w, cfg):
    cal = w["store_days"]
    for thr, mult in cfg["base_rate"]["steps"]:
        below = cal[(cal.util_forecast > thr - 0.02) & (cal.util_forecast < thr)].step_mult
        above = cal[(cal.util_forecast >= thr) & (cal.util_forecast < thr + 0.02)].step_mult
        assert below.max() < above.min()
        assert above.min() == pytest.approx(mult)


def test_busy_days_bring_buyers_more_willing_to_pay(w):
    d = w["store_days"]
    assert np.corrcoef(d.util_forecast, d.demand_z)[0, 1] > 0.5


def test_ab_split_and_factors(w, cfg):
    s = w["sessions"]
    ab = s[(s.search_date >= cfg["experiment"]["start"]) & s.reached_addons]
    assert abs(ab.arm.eq("treatment").mean() - 0.5) < 0.03
    t = ab[ab.arm == "treatment"]
    assert set(np.round(t.factor_ldw.unique(), 2)) <= set(cfg["experiment"]["factors"])
    c = ab[ab.arm == "control"]
    assert (c.factor_ldw == 1.0).all()
    pre = s[s.search_date < cfg["experiment"]["start"]]
    assert (pre.arm == "none").all()


def test_small_stores_exist(obs):
    o = obs["offers"]
    o = o[o.logged_full]
    per_month = o.groupby(["store_id", o.search_date.dt.to_period("M")]).size().groupby("store_id").median()
    assert (per_month < 50).sum() >= 3


def test_lost_searches_missing_before_full_logging(obs, cfg):
    o = obs["offers"]
    early = o[o.search_date < cfg["logging"]["full_from"]]
    assert early.booked.all()
    late = o[o.search_date >= cfg["logging"]["full_from"]]
    assert (~late.booked).any()


def test_missingness_depends_on_price(w):
    s = w["sessions"]
    r = s[s.reached_addons]
    q = (r.price_ldw + r.price_sli + r.price_rsa) / r.base_rate
    hi = r[q > q.median()].abandoned.mean()
    lo = r[q <= q.median()].abandoned.mean()
    assert hi > lo


def test_observed_tables_hide_the_truth(obs):
    hidden = {"segment", "demand_z", "shock", "need_seat"}
    for name, df in obs.items():
        assert not hidden & set(df.columns), name
        assert not any(c.startswith("p_") for c in df.columns), name


def test_truth_covers_every_store_addon_segment(w, cfg):
    t = w["truth"]
    n = len(w["stores"]) * len(cfg["addons"]) * 2
    assert len(t) == n
    assert t.elasticity_ref.lt(0).all()


def test_claims_only_for_bookings(w):
    s = w["sessions"].set_index("session_id")
    c = w["claims"]
    assert s.loc[c.session_id, "booked"].all()
    assert (c.cost > 0).all()
