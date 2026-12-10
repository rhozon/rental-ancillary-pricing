"""Gather results/*.json and a few figures from the observed data into app/data.json for the page.

Usage: python -m scripts.export_app [data_dir]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from anc import identify as I

ROOT = Path(__file__).resolve().parent.parent


def icc(y, g):
    """One-way ANOVA intra-class correlation of y within groups g."""
    d = pd.DataFrame({"y": y, "g": g})
    k = d.groupby("g")["y"].agg(["mean", "size"])
    n, K = len(d), len(k)
    m0 = (n - (k["size"] ** 2).sum() / n) / (K - 1)
    msb = (k["size"] * (k["mean"] - d["y"].mean()) ** 2).sum() / (K - 1)
    msw = ((d["y"] - d.groupby("g")["y"].transform("mean")) ** 2).sum() / (n - K)
    return float((msb - msw) / (msb + (m0 - 1) * msw)), float(d.groupby("g").size().mean())


def experiment_inputs(offers):
    b = I._booked(offers, "ab")
    days = pd.to_datetime(b["search_date"]).dt.normalize().nunique()
    sw = b["store_id"] + "|" + pd.to_datetime(b["search_date"]).dt.strftime("%G-%V")
    # A switchback compares store-weeks of the same store, so permanent store differences drop out:
    # the correlation that costs power is the one left after removing each store's mean.
    y = b["take_ldw"].astype(float)
    rho_raw, _ = icc(y, sw)
    rho, m = icc(y - y.groupby(b["store_id"]).transform("mean"), sw)
    return {"offers_per_day": len(b) / days, "days": int(days), "store_week_icc": rho, "offers_per_store_week": m,
            "store_week_icc_raw": rho_raw, "stores": int(b["store_id"].nunique())}


def main(data_dir):
    res = {k: json.loads((ROOT / "results" / f"{k}.json").read_text(encoding="utf-8")) for k in ("s51", "s52", "s53", "s54", "s6")}
    offers = pd.read_parquet(Path(data_dir) / "observed" / "offers.parquet")
    res["experiment"] = experiment_inputs(offers)
    res["meta"] = {"note": "Synthetic data from anc/world.py; see ASSUMPTIONS.md. Not data from any company."}
    out = ROOT / "app" / "data.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    print(out, out.stat().st_size, res["experiment"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
