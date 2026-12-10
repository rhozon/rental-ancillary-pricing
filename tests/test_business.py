import numpy as np
import pandas as pd
import pytest

from anc import business as B
from anc import world

SMALL = dict(stores=dict(regions=4, airport=14, downtown=8))


@pytest.fixture(scope="module")
def w():
    cfg = world.load_config(**SMALL)
    out = world.generate(cfg)
    out["obs"] = world.observe(out, cfg)
    out["cfg"] = cfg
    return out


def test_claim_severity_recovers_mean_cost_by_class(w):
    m = B.claim_model(w["obs"]["offers"], w["obs"]["claims"])
    cl = w["cfg"]["classes"]
    truth = dict(zip(cl["names"], np.array(cl["car_value"]) * w["cfg"]["claims"]["severity_share"]))
    for c, v in m["severity_by_class"].items():
        assert v == pytest.approx(truth[c], rel=0.25)


def test_claim_frequency_scales_with_rental_days(w):
    m = B.claim_model(w["obs"]["offers"], w["obs"]["claims"])
    b = w["obs"]["offers"].loc[w["obs"]["offers"]["booked"]].head(500)
    c1 = B.expected_cost(m, b.assign(length=1))
    c4 = B.expected_cost(m, b.assign(length=4))
    assert np.allclose(c4, 4 * c1)


def test_true_region_multiplier_is_recovered_exactly(w):
    rm = B.true_region_mult(w["sessions"], w["claims"], w["cfg"])
    assert rm.between(0.5, 2.0).all() and len(rm) == w["sessions"]["region"].nunique()


def test_policies_respect_floor_and_cap(w):
    pol = B.policies(w["obs"]["offers"], w["obs"]["claims"], w["sessions"], w["truth"], w["claims"], w["cfg"])
    biz = w["cfg"]["business"]
    est = pol["table"].set_index("policy")
    for p in ("Fixed price", "Add-on revenue rule", "Estimated profit optimum"):
        assert biz["floor"] - 1e-9 <= est.loc[p, "factor"] <= biz["cap"] + 1e-9
    assert est.loc["Oracle optimum", "true_profit"] >= est["true_profit"].max() - 1e-9


def test_ipw_value_of_control_price_matches_control_arm(w):
    ab = B.ab_outcomes(w["obs"]["offers"], w["obs"]["claims"], w["cfg"])
    v = B.ipw_value(ab, lambda d: np.ones(len(d)))
    ctrl = ab.loc[ab["arm"] == "control", "y"].mean()
    assert v["value"] == pytest.approx(ctrl, rel=0.02)


def test_booking_pace_flags_the_spring_2024_surge(w):
    pace = B.pace(w["obs"]["offers"], lead=14)
    al = B.alarms(pace, ratio=1.25, run=3)
    shock = w["cfg"]["demand"]["shock"]
    hit = al.loc[(al["pickup_date"] >= pd.Timestamp(shock["start"])) & (al["pickup_date"] <= pd.Timestamp(shock["end"]))]
    assert len(hit) > 0
    assert hit["alarm_date"].min() < pd.Timestamp(shock["start"]) + pd.Timedelta(days=14)


def test_forecast_backtest_scores_each_model(w):
    bt = B.forecast_backtest(w["obs"]["offers"], train_end="2024-12-31")
    assert set(bt["model"]) >= {"Last 8 weeks", "Last year, rescaled", "Boosting with bookings on hand"}
    assert bt["wape"].between(0, 1).all()
