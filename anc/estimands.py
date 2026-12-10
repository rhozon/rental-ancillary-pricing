"""The quantities every method is scored against, computed from the hidden truth.

Elasticity of an add-on's take rate with respect to its own price, averaged over a set of offers:

    E = sum_i slope_i * p_i * (1 - p_i) / sum_i p_i

where p_i is the true take probability and slope_i the true logit slope on the log price index
for that customer's store and segment. It is the percentage change in add-ons sold for a 1%
price change, holding the base rate fixed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def true_slopes(sessions, truth, addon):
    t = truth.loc[truth["addon"] == addon, ["store_id", "segment", "slope"]]
    return sessions[["store_id", "segment"]].merge(t, on=["store_id", "segment"], how="left")["slope"].to_numpy()


def true_elasticity(sessions, truth, addon, mask=None, by=None):
    s = sessions if mask is None else sessions.loc[np.asarray(mask)]
    p = s[f"p_{addon}"].to_numpy()
    num = true_slopes(s, truth, addon) * p * (1 - p)
    if by is None:
        return float(np.nansum(num) / np.nansum(p))
    g = pd.DataFrame({"by": s[by].to_numpy(), "num": num, "p": p}).groupby("by")[["num", "p"]].sum()
    return g["num"] / g["p"]


ABANDON_PRICES = ("ldw", "sli", "rsa")  # add-ons whose price enters the abandonment index


def true_total_elasticity(sessions, truth, addon, abandon_slope, mask=None):
    """Elasticity of add-ons sold per offer: the take response plus the bookings lost to the price.

    sold_i = (1 - a_i) * p_i with a_i the abandonment probability. Raising the add-on price by 1%
    lowers p_i through the take slope and raises a_i through the abandonment index
    q = (ldw + sli + rsa) / base rate, whose log-derivative in the add-on's price is price / base rate.
    """
    s = sessions if mask is None else sessions.loc[np.asarray(mask)]
    p = s[f"p_{addon}"].to_numpy()
    a = s["p_abandon"].to_numpy()
    d_take = (1 - a) * true_slopes(s, truth, addon) * p * (1 - p)
    d_book = np.zeros_like(p)
    if addon in ABANDON_PRICES:
        d_book = -p * a * (1 - a) * abandon_slope * (s[f"price_{addon}"] / s["base_rate"]).to_numpy()
    return float(np.nansum(d_take + d_book) / np.nansum((1 - a) * p))
