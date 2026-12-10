import numpy as np
import pandas as pd
import pytest

from anc import estimands, thin, world

MID = dict(start="2025-01-01", end="2025-12-31", stores=dict(regions=4, airport=14, downtown=8),
           experiment=dict(start="2025-05-01"), logging=dict(full_from="2025-03-01"))


@pytest.fixture(scope="module")
def w():
    cfg = world.load_config(**MID)
    out = world.generate(cfg)
    out["obs"] = world.observe(out, cfg)
    return out


def test_no_between_store_variance_when_estimates_agree():
    est = pd.DataFrame({"est": [-0.7] * 6, "se": [0.1, 0.2, 0.3, 0.1, 0.2, 0.3]})
    assert thin.dersimonian_laird(est["est"], est["se"]) == pytest.approx(0.0)


def test_shrinkage_moves_noisy_stores_more():
    est = pd.DataFrame({"store_id": list("abcd"), "group": ["g"] * 4,
                        "est": [-0.2, -1.6, -0.4, -1.0], "se": [0.05, 0.05, 1.0, 1.0]})
    out = thin.shrink(est, "group")
    move = (out["post"] - out["est"]).abs()
    assert move[2] > move[0] and move[3] > move[1]
    assert out["post"].between(-1.6, -0.2).all()


def test_prior_pulls_the_mean_toward_it():
    est = pd.DataFrame({"store_id": list("abc"), "group": ["g"] * 3, "est": [-0.5, -0.6, -0.7], "se": [0.3] * 3})
    loose = thin.shrink(est, "group", prior=(-2.0, 10.0))
    tight = thin.shrink(est, "group", prior=(-2.0, 0.05))
    assert tight["post"].mean() < loose["post"].mean() - 0.5


def test_target_encoding_shrinks_small_groups():
    train = pd.DataFrame({"k": ["a"] * 2 + ["b"] * 200, "y": [1, 1] + [0] * 100 + [1] * 100})
    enc = thin.target_encode(train, "k", "y", m=20)
    assert enc["a"] < 0.7 and enc["b"] == pytest.approx(0.5, abs=0.01)


def test_partial_pooling_beats_no_pooling_on_small_stores(w):
    s = w["sessions"]
    truth = estimands.true_elasticity(s, w["truth"], "ldw", mask=s["booked"] & (s["arm"] != "none"), by="store_id")
    board = thin.scoreboard(w["obs"]["offers"], w["obs"]["stores"], truth, "ldw")
    small = board.loc[board["size"] == "small"].set_index("method")["rmse"]
    assert small["partial pooling (region)"] < small["no pooling"]


def test_model_comparison_reports_fit_and_price_response(w):
    res = thin.compare_models(w["obs"]["offers"], w["obs"]["stores"], "ldw", split="2025-10-01")
    assert {"logit, few variables", "gradient boosting, all variables"} <= set(res["model"])
    assert np.isfinite(res["log_loss"]).all()
    assert res["elasticity"].notna().all()


def test_public_variables_help_forecast_bookings(w):
    res = thin.demand_forecast(w["obs"]["offers"], w["obs"]["store_days"], w["obs"]["stores"], split="2025-09-01")
    every = res.loc[res["size"] == "all"].set_index("model")["wape"]
    assert every["store history + public series"] < every["store history only"]


def test_forecast_does_not_read_same_day_weather(w):
    # scrambling the test period's weather must not move the forecast: it is not known in advance
    sd = w["obs"]["store_days"].copy()
    late = pd.to_datetime(sd["date"]) >= "2025-09-01"
    sd.loc[late, "bad_weather"] = ~sd.loc[late, "bad_weather"].astype(bool)
    a = thin.demand_forecast(w["obs"]["offers"], w["obs"]["store_days"], w["obs"]["stores"], split="2025-09-01")
    b = thin.demand_forecast(w["obs"]["offers"], sd, w["obs"]["stores"], split="2025-09-01")
    assert np.allclose(a["wape"], b["wape"])
