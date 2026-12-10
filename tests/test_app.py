"""The page's JavaScript (app/core.js) against the Python it mirrors."""
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from anc import business as B

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "app" / "data.json"
pytestmark = pytest.mark.skipif(shutil.which("node") is None or not DATA.exists(), reason="needs node and app/data.json")


def node(expr):
    js = f"const R = require({json.dumps(str(ROOT / 'app' / 'core.js'))}); const D = require({json.dumps(str(DATA))});" \
         f"process.stdout.write(JSON.stringify({expr}));"
    return json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)


def test_alarms_match_python():
    d = json.loads(DATA.read_text(encoding="utf-8"))
    s = pd.DataFrame(d["s6"]["pace"]["series"]).assign(lead=14)
    s["pickup_date"] = pd.to_datetime(s["pickup_date"])
    py = B.alarms(s, ratio=1.25, run=3)
    js = node("R.alarms(D.s6.pace.series, 1.25, 3, 14)")
    assert [a["alarm_date"] for a in js] == [str(x.date()) for x in py["alarm_date"]]
    sc = node("R.scoreAlarms(R.alarms(D.s6.pace.series, 1.25, 3, 14), D.s6.pace.shock_start, '2024-05-26')")
    assert sc["first"] == d["s6"]["pace"]["first_alarm_in_shock"]
    assert sc["falseAlarms"] == d["s6"]["pace"]["false_alarms"]


def test_test_length_reproduces_the_observed_test():
    d = json.loads(DATA.read_text(encoding="utf-8"))
    p, e = d["s51"]["power"], d["experiment"]
    days = node(f"R.daysToConclude({{se: {p['se_plain']}, days: {p['days']}, perDay: {e['offers_per_day']}, saved: {p['variance_saved']}}},"
                f" {e['offers_per_day']}, {p['mde_plain']}, false)")
    assert days == pytest.approx(p["days"], rel=0.01)  # inputs rounded to 4 decimals in the JSON


def test_profit_curve_reading_hits_grid_points():
    d = json.loads(DATA.read_text(encoding="utf-8"))
    row = d["s6"]["profit_curve"][30]
    v = node(f"R.at(D.s6.profit_curve, {row['factor']}, 'true_profit')")
    assert v == pytest.approx(row["true_profit"])
