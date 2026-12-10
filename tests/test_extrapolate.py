import numpy as np
import pandas as pd
import pytest

from anc import extrapolate as X


def _clustered(seed=0, k=40, m=200):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(k), m)
    p = 1 / (1 + np.exp(-(rng.normal(0, 0.8, k)[g])))
    x = rng.normal(0, 0.05, k * m)
    y = (rng.random(k * m) < np.clip(p - 0.5 * x, 0, 1)).astype(float)
    return pd.DataFrame({"g": g, "row": np.arange(k * m), "x": x, "y": y})


def test_bootstrap_point_matches_plain_estimates():
    df = _clustered()
    m = X.boot(df, "y", None, "g", b=50, seed=1)
    assert m["est"] == pytest.approx(df["y"].mean())
    s = X.boot(df, "y", "x", "g", b=50, seed=1)
    slope = np.polyfit(df["x"], df["y"], 1)[0]
    assert s["est"] == pytest.approx(slope / df["y"].mean())


def test_cluster_bootstrap_wider_than_iid_when_clusters_differ():
    df = _clustered()
    iid = X.boot(df, "y", None, "row", b=200, seed=2)
    clu = X.boot(df, "y", None, "g", b=200, seed=2)
    assert clu["se"] > 3 * iid["se"]


def test_raking_matches_every_margin():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.choice(["x", "y"], 1000, p=[0.9, 0.1]), "b": rng.choice(["u", "v", "w"], 1000)})
    margins = {"a": {"x": 0.6, "y": 0.4}, "b": {"u": 0.2, "v": 0.3, "w": 0.5}}
    wt = X.rake(df, margins)
    for col, target in margins.items():
        share = pd.Series(wt).groupby(df[col].to_numpy()).sum() / wt.sum()
        for k, v in target.items():
            assert share[k] == pytest.approx(v, abs=1e-3)


def test_poststratification_reaches_the_universe_mean():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"kind": ["air"] * 900 + ["down"] * 100})
    df["y"] = np.where(df["kind"] == "air", 0.3, 0.7) + rng.normal(0, 0.01, 1000)
    wt = X.rake(df, {"kind": {"air": 0.5, "down": 0.5}})
    assert np.average(df["y"], weights=wt) == pytest.approx(0.5, abs=0.01)


SMALL = dict(start="2025-01-01", end="2025-12-31", stores=dict(regions=4, airport=10, downtown=6),
             experiment=dict(start="2025-07-01"), logging=dict(full_from="2025-03-01"))


@pytest.fixture(scope="module")
def w():
    from anc import world
    cfg = world.load_config(**SMALL)
    out = world.generate(cfg)
    out["obs"] = world.observe(out, cfg)
    return out


def test_boosting_is_flat_beyond_the_tested_prices(w):
    r = X.out_of_range(w["obs"]["offers"], w["sessions"], w["truth"], "ldw", factors=(1.10, 1.32, 1.54)).set_index("factor")
    assert r.loc[1.54, "Boosting"] == pytest.approx(r.loc[1.10, "Boosting"], abs=1e-9)
    assert abs(r.loc[1.10, "Logit in log price"] - r.loc[1.10, "truth"]) < 0.02


def test_universe_truth_moves_with_the_mix(w):
    s = w["sessions"]
    ab = s["booked"] & (s["arm"] != "none")
    air = X.universe_truth(s, w["truth"], "ldw", {"airport": 1.0, "downtown": 0.0}, mask=ab)
    down = X.universe_truth(s, w["truth"], "ldw", {"airport": 0.0, "downtown": 1.0}, mask=ab)
    mid = X.universe_truth(s, w["truth"], "ldw", {"airport": 0.5, "downtown": 0.5}, mask=ab)
    assert down < air
    assert min(air, down) <= mid <= max(air, down)


def test_coverage_table_has_one_row_per_statistic_and_cluster():
    cov = X.coverage(SMALL, reps=3, b=40, seed0=100)
    assert set(cov["cluster"]) == {"offer", "store-week", "store"}
    assert cov[["covers_world", "covers_process"]].isin([True, False]).all().all()
    lvl = cov.loc[cov["stat"] == "take_rate"].groupby("cluster")["se"].mean()
    assert lvl["store"] > lvl["offer"]
