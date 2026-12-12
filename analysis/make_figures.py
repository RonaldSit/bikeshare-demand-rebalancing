"""README figures from outputs/ (no recomputation)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "figures"

# Reference categorical palette (validated order) and text inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CITY_LABEL = {"nyc": "New York", "toronto": "Toronto"}
POLICY = {
    "static": ("Static plan (same weekday, last 4 weeks)", ORANGE, "-"),
    "forecast_mean": ("Forecast, allocated by mean", AQUA, "-"),
    "forecast_distribution": ("Forecast, allocated by distribution", BLUE, "-"),
    "oracle": ("Perfect hindsight (lower bound)", INK2, "--"),
}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110,
})


def budget_curves(res: dict) -> None:
    cur = pd.read_csv(OUT / "budget_curves.csv")
    cur = cur[cur.target == "bikes_needed"]
    cities = [c for c in ("nyc", "toronto") if c in set(cur.city)]
    fig, axes = plt.subplots(1, len(cities), figsize=(5.2 * len(cities), 3.9), squeeze=False)
    for ax, c in zip(axes[0], cities):
        d = cur[cur.city == c]
        for p, (label, color, ls) in POLICY.items():
            s = d[d.policy == p].sort_values("level")
            ax.plot(s.level * 100, s.shortfall, color=color, lw=2, ls=ls, label=label,
                    marker="o" if p != "oracle" else None, ms=4)
        r = res["cities"][c]["rebalancing"]["bikes_needed"]
        red = r["reduction_vs_static"]["forecast_distribution"]
        ax.axvline(100, color=INK2, lw=0.8, ls=":")
        word = "fewer" if red["point"] >= 0 else "more"
        ax.set_title(f"{CITY_LABEL[c]}: {abs(red['point']):.0%} {word} departures without a bike at today's budget\n"
                     f"(95% CI {red['ci_low']:.0%} to {red['ci_high']:.0%})", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Bikes positioned at 04:00, % of the static plan's total")
        ax.set_ylabel("Departures without a bike, per day")
        ax.set_ylim(bottom=0)
    axes[0][0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "budget_curves.png", bbox_inches="tight")
    plt.close(fig)


def example_week(res: dict) -> None:
    wk = pd.read_csv(OUT / "hourly_example_week.csv", parse_dates=["ts_hour"])
    cities = [c for c in ("nyc", "toronto") if c in set(wk.city)]
    fig, axes = plt.subplots(len(cities), 1, figsize=(10, 2.9 * len(cities)), squeeze=False)
    for ax, c in zip(axes[:, 0], cities):
        d = wk[wk.city == c].sort_values("ts_hour")
        ax.fill_between(d.ts_hour, d.pi_lo, d.pi_hi, color=BLUE, alpha=0.18, lw=0, label="80% prediction interval")
        ax.plot(d.ts_hour, d.pred_gbm, color=BLUE, lw=2, label="Day-ahead forecast")
        ax.plot(d.ts_hour, d.departures, color=INK, lw=1.2, label="Actual departures")
        ax.plot(d.ts_hour, d.pred_seasonal_naive, color=ORANGE, lw=1.2, ls="--", label="Same hour last week")
        h = res["cities"][c]["hourly_forecast"]
        ax.set_title(f"{CITY_LABEL[c]}: busiest station, one July week (hourly WAPE over all test months: "
                     f"forecast {h['metrics']['pred_gbm']['wape']:.0%}, best baseline "
                     f"{h['metrics'][h['best_baseline']]['wape']:.0%})", loc="left", fontsize=10, color=INK)
        ax.set_ylabel("Departures / hour")
        ax.set_ylim(bottom=0)
    axes[0][0].legend(loc="upper left", fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(FIG / "example_week.png", bbox_inches="tight")
    plt.close(fig)


def weather_effects(res: dict) -> None:
    cities = [c for c in ("nyc", "toronto") if c in res["cities"]]
    levels = [("rain_light", "Light rain\n0.5–5 mm"), ("rain_moderate", "Moderate\n5–15 mm"),
              ("rain_heavy", "Heavy\n>15 mm")]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    colors = {"nyc": BLUE, "toronto": ORANGE}
    width = 0.32
    for j, c in enumerate(cities):
        e = res["cities"][c]["weather_glm"]["effects"]
        for i, (k, _) in enumerate(levels):
            x = i + (j - (len(cities) - 1) / 2) * width
            v = e[k]
            ax.plot([x, x], [v["ci_low"] * 100, v["ci_high"] * 100], color=colors[c], lw=2)
            ax.plot(x, v["pct"] * 100, "o", color=colors[c], ms=8, label=CITY_LABEL[c] if i == 0 else None)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(levels)), [l for _, l in levels])
    ax.set_ylabel("Change in daily trips vs a dry day, %")
    ax.set_title("Rain effect on daily trips (NB regression, 95% CI, HAC errors)", loc="left", fontsize=10, color=INK)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "weather_effects.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    global OUT, FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT), help="outputs directory written by run_analysis.py")
    OUT = Path(ap.parse_args().out)
    FIG = OUT / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    res = json.loads((OUT / "results.json").read_text())
    budget_curves(res)
    example_week(res)
    weather_effects(res)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
