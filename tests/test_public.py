import numpy as np
import pandas as pd
import pytest

from anc import public, world


@pytest.fixture(scope="module")
def pub():
    return public.load()


def test_daily_series_cover_the_window_without_gaps(pub):
    d = pub["daily"]
    assert d["date"].min() == pd.Timestamp("2023-01-01")
    assert d["date"].max() == pd.Timestamp("2025-12-31")
    assert len(d) == 1096
    assert d[["tsa_mult", "market_index", "gas_price"]].notna().all().all()


def test_tsa_profile_is_relative_to_each_year(pub):
    d = pub["daily"]
    means = d.groupby(d["date"].dt.year)["tsa_mult"].mean()
    assert np.allclose(means, 1.0, atol=1e-9)
    by_dow = d.groupby(d["date"].dt.dayofweek)["tsa_mult"].mean()
    assert by_dow.idxmin() == 1  # Tuesday is the quietest day at checkpoints


def test_sunday_after_thanksgiving_is_busy(pub):
    d = pub["daily"].set_index("date")["tsa_mult"]
    assert d[pd.Timestamp("2024-12-01")] > 1.15


def test_market_index_is_rental_cpi_rebased(pub):
    d = pub["daily"]
    assert d.loc[d["date"] == "2023-01-15", "market_index"].iloc[0] == pytest.approx(1.0)
    assert d["market_index"].between(0.7, 1.3).all()


def test_gas_price_in_plausible_range(pub):
    assert pub["daily"]["gas_price"].between(2.5, 5.5).all()


def test_weather_has_one_station_per_region(pub):
    wx = pub["weather"]
    assert wx["region"].nunique() == 12
    share = wx.groupby("region")["bad_weather"].mean()
    assert share.between(0.0, 0.30).all() and share.max() > 0.03


def test_world_uses_public_calendar_when_enabled():
    cfg = world.load_config(start="2025-01-01", end="2025-03-31", stores=dict(regions=3, airport=3, downtown=2),
                            experiment=dict(start="2025-03-01"), logging=dict(full_from="2025-02-01"))
    assert cfg["calibration"]["public"] is True
    w = world.generate(cfg)
    cal = w["calendar"].merge(public.load()["daily"], on="date", suffixes=("", "_pub"))
    assert np.allclose(cal["market_index"], cal["market_index_pub"])
    assert np.allclose(cal["gas_price"], cal["gas_price_pub"])
    assert np.allclose(cal["demand_mult"], cal["tsa_mult"])


def test_bad_weather_cuts_demand():
    base = dict(start="2025-01-01", end="2025-03-31", stores=dict(regions=3, airport=3, downtown=2),
                experiment=dict(start="2025-03-01"), logging=dict(full_from="2025-02-01"))
    on = world.generate(world.load_config(**base))
    off = world.generate(world.load_config(**base, calibration=dict(weather_mult=1.0)))
    a, b = on["store_days"], off["store_days"]
    bad = a["bad_weather"].to_numpy()
    assert bad.any()
    assert np.allclose(a["lam"].to_numpy()[~bad], b["lam"].to_numpy()[~bad])
    assert (a["lam"].to_numpy()[bad] < b["lam"].to_numpy()[bad]).all()
