import numpy as np
import pandas as pd
import pytest

from anc import estimands, missing, world

MID = dict(start="2024-07-01", end="2025-12-31", stores=dict(regions=4, airport=14, downtown=8),
           experiment=dict(start="2025-07-01"), logging=dict(full_from="2025-03-01"))


@pytest.fixture(scope="module")
def w():
    cfg = world.load_config(**MID)
    out = world.generate(cfg)
    out["obs"] = world.observe(out, cfg)
    out["cfg"] = cfg
    return out


def _pre(w):
    s = w["sessions"]
    return s["reached_addons"] & (s["search_date"] < pd.Timestamp(MID["logging"]["full_from"]))


def test_abandonment_is_not_at_random(w):
    m = missing.mechanism(w["obs"]["offers"])
    assert m["q_abandoned"] > m["q_booked"]
    assert m["mcar_z"] > 3


def test_abandon_model_recovers_the_price_slope(w):
    fit = missing.abandon_model(w["obs"]["offers"])
    assert fit["slope"] == pytest.approx(w["cfg"]["abandon"]["slope"], abs=1.0)


def test_weighting_recovers_lost_offers_before_full_logging(w):
    r = missing.impute_pre(w["obs"]["offers"], m=10, seed=1)
    truth = w["sessions"].loc[_pre(w), "abandoned"].mean()
    assert r["ignore"] == 0.0
    assert r["estimate"] == pytest.approx(truth, abs=0.02)
    assert r["se_total"] > r["se_within"]


def test_lee_bounds_collapse_without_differential_attrition():
    rng = np.random.default_rng(0)
    n = 4000
    d = rng.random(n) < 0.5
    y = rng.random(n) < np.where(d, 0.4, 0.5)
    obs = rng.random(n) < 0.8
    b = missing.lee_bounds(pd.DataFrame({"d": d, "y": y.astype(float), "observed": obs}), "d", "y", "observed")
    assert b["hi"] - b["lo"] < 0.03
    assert b["naive"] == pytest.approx(-0.1, abs=0.04)


def test_lee_bounds_contain_the_effect_on_the_always_observed():
    # a higher price makes the least keen customers leave (monotone selection); among those who
    # stay under both prices the effect is -0.05, while the naive difference is biased upward
    rng = np.random.default_rng(6)
    n = 200000
    keen = rng.random(n)
    d = rng.random(n) < 0.5
    observed = keen > np.where(d, 0.25, 0.10)
    y = (rng.random(n) < 0.2 + 0.5 * keen - 0.05 * d).astype(float)
    df = pd.DataFrame({"d": d, "y": y, "obs": observed})
    b = missing.lee_bounds(df, "d", "y", "obs")
    assert b["naive"] > -0.05 + 0.02
    assert b["lo"] <= -0.05 <= b["hi"]
    assert b["trim_share"] == pytest.approx(0.15 / 0.90, abs=0.01)


def test_total_elasticity_counts_lost_bookings(w):
    s = w["sessions"]
    ab = s["reached_addons"] & (s["arm"] != "none")
    take_only = estimands.true_elasticity(s, w["truth"], "ldw", mask=s["booked"] & ab)
    total = estimands.true_total_elasticity(s, w["truth"], "ldw", w["cfg"]["abandon"]["slope"], mask=ab)
    assert total < take_only


def test_full_funnel_ab_estimates_total_elasticity(w):
    s = w["sessions"]
    ab = s["reached_addons"] & (s["arm"] != "none")
    total = estimands.true_total_elasticity(s, w["truth"], "ldw", w["cfg"]["abandon"]["slope"], mask=ab)
    r = missing.per_offer_ab(w["obs"]["offers"], "ldw")
    assert abs(r["elasticity"] - total) < 3 * r["se"]
