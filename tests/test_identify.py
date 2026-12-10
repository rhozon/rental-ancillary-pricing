import numpy as np
import pandas as pd
import pytest

from anc import estimands, identify, world

MID = dict(start="2025-01-01", end="2025-12-31", stores=dict(regions=4, airport=10, downtown=5),
           experiment=dict(start="2025-07-01"), logging=dict(full_from="2025-03-01"))


@pytest.fixture(scope="module")
def w():
    cfg = world.load_config(**MID)
    out = world.generate(cfg)
    out["obs"] = world.observe(out, cfg)
    return out


# --- building blocks on data with a known answer -------------------------------------------

def test_cells_give_the_same_logit_as_rows():
    rng = np.random.default_rng(0)
    n = 20000
    df = pd.DataFrame({"g": rng.integers(0, 4, n), "x": rng.choice([0.2, 0.3, 0.4], n)})
    df["y"] = rng.random(n) < 1 / (1 + np.exp(-(0.5 - 1.5 * np.log(df["x"] / 0.3) + 0.2 * df["g"])))
    rows = identify.logit(df.assign(lx=np.log(df["x"])), "y", ["lx", "g"])
    cells = identify.to_cells(df.assign(lx=np.log(df["x"])), ["lx", "g"], "y")
    agg = identify.logit(cells, "k", ["lx", "g"], n="n")
    assert len(cells) <= 12
    assert np.allclose(rows["params"], agg["params"], atol=1e-6)
    assert np.allclose(rows["bse"], agg["bse"], atol=1e-6)


def test_rd_recovers_a_known_jump():
    rng = np.random.default_rng(1)
    x = rng.uniform(0.5, 1.0, 40000)
    y = 0.3 + 0.4 * (x - 0.7) - 0.05 * (x >= 0.7) + rng.normal(0, 0.2, x.size)
    est = identify.rd_jump(x, y, cutoff=0.7, h=0.08)
    assert est["jump"] == pytest.approx(-0.05, abs=0.015)
    assert est["se"] < 0.01


def test_2sls_recovers_a_known_slope_where_ols_fails():
    rng = np.random.default_rng(2)
    n = 50000
    u = rng.normal(size=n)
    z = rng.normal(size=n)
    x = 0.8 * z + u + rng.normal(size=n)
    y = -0.5 * x + 1.5 * u + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "g": rng.integers(0, 10, n)})
    iv = identify.tsls(df, "y", "x", ["z"], fe="g")
    ols = identify.tsls(df, "y", "x", [], fe="g")
    assert iv["coef"] == pytest.approx(-0.5, abs=0.05)
    assert iv["first_stage_F"] > 100
    assert ols["coef"] > -0.2


def test_cuped_keeps_the_estimate_and_cuts_variance():
    rng = np.random.default_rng(3)
    n = 40000
    cov = rng.normal(size=n)
    t = rng.random(n) < 0.5
    y = 0.4 * cov + 0.1 * t + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"y": y, "d": t.astype(float), "c": cov})
    a = identify.ab_effect(df, "y", "d")
    b = identify.ab_effect(df, "y", "d", covariate="c")
    assert b["coef"] == pytest.approx(0.1, abs=0.02)
    assert b["se"] < a["se"] * 0.9


# --- on the synthetic world -----------------------------------------------------------------

def test_true_elasticity_is_negative_and_bounded(w):
    e = estimands.true_elasticity(w["sessions"], w["truth"], "ldw", mask=w["sessions"]["booked"])
    assert -2.0 < e < -0.2


def test_naive_regression_is_more_negative_than_the_truth(w):
    s = w["sessions"]
    res = identify.naive(w["obs"]["offers"], "ldw")
    truth = estimands.true_elasticity(s, w["truth"], "ldw", mask=s["booked"] & (s["arm"] == "none"))
    assert res["elasticity"] < truth


def test_experiment_covers_the_truth(w):
    s = w["sessions"]
    res = identify.experiment(w["obs"]["offers"], "ldw")
    truth = estimands.true_elasticity(s, w["truth"], "ldw", mask=s["booked"] & (s["arm"] != "none"))
    assert abs(res["elasticity"] - truth) < 3 * res["se"] + 0.05


def test_negative_control_flags_confounding(w):
    # roadside assistance is priced in dollars: the base rate is not in its price index, so with
    # its price fixed the base rate can only move its take through demand. A positive slope is
    # confounding, and the generator puts it there (busy days bring buyers more willing to buy).
    nc = identify.negative_control(w["obs"]["offers"], ["rsa"])
    assert nc.loc["rsa", "coef"] > 2 * nc.loc["rsa", "se"]


def test_rd_controls_remove_a_jump_in_observed_mix():
    rng = np.random.default_rng(4)
    n = 60000
    x = rng.uniform(0.6, 0.8, n)
    corp = rng.random(n) < 0.3 + 0.15 * (x >= 0.7)          # mix jumps at the step
    y = 0.4 + 0.2 * (x - 0.7) - 0.03 * (x >= 0.7) + 0.2 * corp + rng.normal(0, 0.2, n)
    plain = identify.rd_jump(x, y, 0.7, 0.08)
    ctrl = identify.rd_jump(x, y, 0.7, 0.08, controls=corp.astype(float)[:, None])
    assert plain["jump"] > 0.0                               # mix swamps the price effect
    assert ctrl["jump"] == pytest.approx(-0.03, abs=0.01)


def test_rd_clustered_se_is_wider_when_clusters_share_shocks():
    rng = np.random.default_rng(5)
    g = rng.integers(0, 40, 40000)
    x = rng.uniform(0.6, 0.8, g.size)
    y = 0.1 * (x >= 0.7) + rng.normal(0, 0.3, 40)[g] * (x >= 0.7) + rng.normal(0, 0.1, g.size)
    assert identify.rd_jump(x, y, 0.7, 0.08, cluster=g)["se"] > 2 * identify.rd_jump(x, y, 0.7, 0.08)["se"]


def test_adjusted_experiment_is_not_noisier(w):
    plain = identify.experiment(w["obs"]["offers"], "ldw")
    adj = identify.experiment(w["obs"]["offers"], "ldw", adjust=True)
    assert adj["se"] <= plain["se"] * 1.01
