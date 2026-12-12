"""Build the single-file interactive dashboard from outputs/ (no recomputation).

    python dashboard/build_dashboard.py  ->  dashboard/index.html
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
TEMPLATE = Path(__file__).with_name("template.html")
TARGET = Path(__file__).with_name("index.html")


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def payload() -> dict:
    res = json.loads((OUT / "results.json").read_text())
    curves = pd.read_csv(OUT / "budget_curves.csv")
    week = pd.read_csv(OUT / "hourly_example_week.csv")
    daily = pd.read_csv(OUT / "daily_shortfall.csv")
    city_daily = pd.read_csv(OUT / "city_daily.csv")
    stations = pd.read_csv(OUT / "station_plan_summary.csv")
    stations = stations[stations.target == "bikes_needed"]

    data: dict = {"year": res["year"], "generated": res["generated"], "cities": {}, "comparison": res.get("comparison")}
    for city, r in res["cities"].items():
        reb = r["rebalancing"]
        data["cities"][city] = {
            "profile": {k: v for k, v in r["profile"].items() if k != "audit"},
            "weather": r["weather_glm"],
            "hourly": r["hourly_forecast"],
            "robust_hourly": r.get("robustness", {}),
            "bikes": reb["bikes_needed"],
            "docks": reb["docks_needed"],
            "curves": _records(curves[(curves.city == city)][["level", "policy", "shortfall", "target"]].round(1)),
            "week": _records(week[week.city == city][["ts_hour", "departures", "pred_gbm", "pi_lo", "pi_hi",
                                                    "pred_seasonal_naive"]].round(2)),
            "daily": _records(daily[daily.city == city].drop(columns=["city"]).round(1)),
            "city_daily": _records(city_daily[city_daily.city == city][["trip_date", "trips", "precip_mm",
                                                                        "temp_mean_c"]]),
            "stations": _records(stations[stations.city == city][["station_name", "lat", "lng", "need_mean",
                                                                  "static_mean", "mu_mean", "activity_tier"]]
                                 .round(3)),
        }
    return data


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT), help="outputs directory written by run_analysis.py")
    ap.add_argument("--target", default=str(TARGET), help="where to write the HTML")
    args = ap.parse_args()
    OUT = Path(args.out)
    target = Path(args.target)
    html = TEMPLATE.read_text()
    blob = json.dumps(payload(), separators=(",", ":")).replace("</", "<\\/")
    target.write_text(html.replace("/*__DATA__*/null", blob))
    print("dashboard ->", target, f"({target.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
