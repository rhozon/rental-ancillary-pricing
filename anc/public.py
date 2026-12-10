"""Public series that calibrate the synthetic world.

Sources (all US federal, public domain):
- TSA checkpoint throughput, daily: shape of travel demand by day (season, weekday, holidays).
- BLS CPI-U car and truck rental (CUUR0000SETA04), monthly: market rate index.
- EIA weekly US regular gasoline retail price (via FRED, GASREGW): refuelling value.
- NOAA GHCN-Daily at 12 large airports: bad-weather days by region.

`process` turns the raw downloads into two small files kept in the repo (public/), so the
generator and CI never need the network. `load` reads them.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "public"
START, END = "2023-01-01", "2025-12-31"
# region code -> airport weather station (one region per station)
STATIONS = {"R00": "ATL", "R01": "ORD", "R02": "DFW", "R03": "DEN", "R04": "LAX", "R05": "JFK",
            "R06": "SFO", "R07": "SEA", "R08": "MIA", "R09": "PHX", "R10": "BOS", "R11": "MSP"}
RAIN_IN, SNOW_IN = 0.5, 1.0


def _bls(files):
    rows = []
    for f in files:
        for r in json.loads(Path(f).read_text())["Results"]["series"][0]["data"]:
            if r["period"].startswith("M") and r["period"] != "M13" and r["value"] != "-":
                rows.append((pd.Period(f"{r['year']}-{r['period'][1:]}", "M"), float(r["value"])))
    return pd.Series(dict(rows)).sort_index()


def process(raw_dir, out_dir=OUT):
    raw = Path(raw_dir)
    days = pd.date_range(START, END, freq="D")

    tsa = pd.read_csv(raw / "tsa_throughput_2023_2025.csv")
    tsa["date"] = pd.to_datetime(tsa["date"], format="%m/%d/%Y")
    tsa = tsa.set_index("date")["throughput"].reindex(days).interpolate()
    tsa_mult = tsa / tsa.groupby(tsa.index.year).transform("mean")

    cpi = _bls(sorted(raw.glob("bls_CUUR0000SETA04*.json")))
    months = pd.period_range(START, END, freq="M")
    cpi = cpi.reindex(months).interpolate()  # BLS skipped Oct 2025 (no collection); fill linearly
    market = (cpi / cpi[pd.Period("2023-01", "M")])[days.to_period("M")].to_numpy()

    gas = pd.read_csv(raw / "fred_GASREGW.csv", parse_dates=["observation_date"]).set_index("observation_date")["GASREGW"]
    gas = gas.reindex(gas.index.union(days)).ffill().reindex(days)

    daily = pd.DataFrame({"date": days, "tsa_throughput": tsa.to_numpy().round().astype(int),
                          "tsa_mult": tsa_mult.to_numpy(), "market_index": market, "gas_price": gas.to_numpy()})

    wx = []
    for region, code in STATIONS.items():
        f = next((raw / "noaa").glob(f"{code}_*.csv"))
        d = pd.read_csv(f, parse_dates=["DATE"]).set_index("DATE").reindex(days)
        prcp, snow = d["PRCP"].fillna(0), d["SNOW"].fillna(0)
        wx.append(pd.DataFrame({"region": region, "station": code, "date": days, "prcp_in": prcp.to_numpy(),
                                "snow_in": snow.to_numpy(),
                                "bad_weather": ((prcp >= RAIN_IN) | (snow >= SNOW_IN)).to_numpy()}))
    weather = pd.concat(wx, ignore_index=True)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out / "daily.csv", index=False, float_format="%.6g")
    weather.to_csv(out / "weather.csv", index=False, float_format="%.6g")
    return {"daily": daily, "weather": weather}


def load(out_dir=OUT):
    out = Path(out_dir)
    return {"daily": pd.read_csv(out / "daily.csv", parse_dates=["date"]),
            "weather": pd.read_csv(out / "weather.csv", parse_dates=["date"])}


if __name__ == "__main__":
    import sys
    res = process(sys.argv[1])
    print({k: len(v) for k, v in res.items()})
