"""All statistics for the README, memo and dashboard -> outputs/results.json (+ CSVs).

Sections
  1. Demand profile and weather sensitivity per city (negative-binomial GLM, HAC errors)
  2. Hourly station demand forecast: rolling-origin back-test vs four baselines,
     Diebold-Mariano tests, weather ablation, conformalised prediction intervals
  3. Overnight rebalancing: station-day bike and dock targets forecast as negative-binomial
     distributions, turned into plans under a fixed budget, scored on realised demand,
     with block-bootstrap confidence intervals
  4. Robustness: weather forecast error, Poisson vs NB, budget levels, seasons,
     holidays, station tiers

Run:  python analysis/run_analysis.py [--db warehouse/bikeshare.duckdb] [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bikeshare import CITIES  # noqa: E402
from bikeshare.allocation import (  # noqa: E402
    allocate_greedy, allocate_oracle, allocate_proportional, estimate_dispersion,
    lookup_dispersion, negbin_quantile, negbin_survival, pit_values, shortfall,
)
from bikeshare.evaluation import (  # noqa: E402
    block_bootstrap_ci, coverage, diebold_mariano, mae, rmse, wape,
)
from bikeshare.features import (  # noqa: E402
    DAILY_FEATURES, DAILY_WEATHER, HOURLY_FEATURES, HOURLY_WEATHER, add_daily_features,
    add_hourly_features, perturb_weather_daily, perturb_weather_hourly, station_hour_profile,
)

OUT = ROOT / "outputs"  # overridden by --out
CALIB_DAYS = 28
FOLD_MONTHS = list(range(4, 13))      # test months April..December; training always starts 1 Jan
TOP_STATIONS_HOURLY = 100             # hourly model: each city's 100 busiest modelled stations
BUDGET_LEVELS = [round(x, 2) for x in np.arange(0.6, 1.61, 0.1)]
SEED = 42


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def hgb(loss: str = "poisson", quantile: float | None = None, max_iter: int = 300) -> HistGradientBoostingRegressor:
    kw = dict(loss=loss, max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=63,
              min_samples_leaf=60, l2_regularization=1.0, random_state=SEED)
    if quantile is not None:
        kw["quantile"] = quantile
    return HistGradientBoostingRegressor(**kw)


# ============================================================================ loading
def load(db: Path) -> dict:
    con = duckdb.connect(str(db), read_only=True)
    cities = [r[0] for r in con.execute("select distinct city from marts.fct_station_day order by 1").fetchall()]
    data = {}
    for c in cities:
        top = con.execute("""
            select station_id from marts.dim_stations
            where city = ? and is_modelled order by trip_ends desc limit ?""", [c, TOP_STATIONS_HOURLY]).df()
        hourly = con.execute("""
            select * from marts.fct_station_hour
            where city = ? and station_id in (select unnest(?::varchar[]))
            order by station_id, ts_hour""", [c, top["station_id"].tolist()]).df()
        daily = con.execute("select * from marts.fct_station_day where city = ? order by station_id, op_date",
                            [c]).df()
        city_daily = con.execute("select * from marts.mart_city_daily where city = ? order by trip_date", [c]).df()
        stations = con.execute("select * from marts.dim_stations where city = ?", [c]).df()
        audit = con.execute("select * from staging.stg_ingest_audit where city = ?", [c]).df()
        data[c] = dict(hourly=hourly, daily=daily, city_daily=city_daily, stations=stations, audit=audit)
        log(c, "hourly rows", len(hourly), "station-days", len(daily))
    return data


# ============================================================================ 1. profile + weather
def weather_glm(city_daily: pd.DataFrame) -> dict:
    d = city_daily.copy()
    d["month"] = pd.to_datetime(d["trip_date"]).dt.month
    d["rain"] = pd.cut(d["precip_mm"], [-0.01, 0.5, 5, 15, 1e9], labels=["dry", "light", "moderate", "heavy"])
    d["snow_day"] = (d["snow_mm"] > 0).astype(int)
    d["is_holiday"] = d["is_holiday"].astype(int)
    formula = ("trips ~ C(day_of_week) + is_holiday + C(month) + bs(temp_mean_c, df=4) "
               "+ C(rain, Treatment('dry')) + wind_mean_ms")
    if d["snow_day"].sum() >= 5:          # Toronto's GHCN record has no snowfall values for 2024
        formula += " + snow_day"
    # Estimate NB alpha from a Poisson fit's Pearson dispersion, then fit the NB GLM with HAC errors.
    pois = smf.glm(formula, d, family=sm.families.Poisson()).fit()
    mu = pois.fittedvalues
    alpha = max(1e-4, float((((d["trips"] - mu) ** 2 - mu) / mu ** 2).mean()))
    m = smf.glm(formula, d, family=sm.families.NegativeBinomial(alpha=alpha)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 7})
    res = {"n_days": int(len(d)), "nb_alpha": alpha, "pseudo_r2_vs_null": float(1 - m.deviance / m.null_deviance)}
    effects = {}
    for lvl in ["light", "moderate", "heavy"]:
        k = f"C(rain, Treatment('dry'))[T.{lvl}]"
        b, se = m.params[k], m.bse[k]
        effects[f"rain_{lvl}"] = {"pct": float(np.exp(b) - 1), "ci_low": float(np.exp(b - 1.96 * se) - 1),
                                  "ci_high": float(np.exp(b + 1.96 * se) - 1),
                                  "days": int((d["rain"] == lvl).sum())}
    b, se = m.params["wind_mean_ms"], m.bse["wind_mean_ms"]
    effects["wind_per_ms"] = {"pct": float(np.exp(b) - 1), "ci_low": float(np.exp(b - 1.96 * se) - 1),
                              "ci_high": float(np.exp(b + 1.96 * se) - 1)}
    # Temperature: predicted trips at 5 C vs 22 C for an average dry weekday in June.
    base = d.iloc[[0]].copy()
    base.loc[:, ["day_of_week", "is_holiday", "month", "rain", "snow_day", "wind_mean_ms"]] = [3, 0, 6, "dry", 0,
                                                                                                d["wind_mean_ms"].mean()]
    temps = list(range(int(np.ceil(d["temp_mean_c"].min())), int(np.floor(d["temp_mean_c"].max())) + 1))
    grid = pd.concat([base.assign(temp_mean_c=t) for t in temps], ignore_index=True)
    grid["rain"] = pd.Categorical(grid["rain"], categories=d["rain"].cat.categories)
    pred = m.predict(grid)
    curve = {int(t): float(p) for t, p in zip(temps, pred)}
    effects["temp_5_vs_22"] = {"ratio": curve[5] / curve[22]}
    res["effects"] = effects
    res["temp_curve_june_weekday"] = curve
    return res


def demand_profile(c: str, dd: dict) -> dict:
    cd = dd["city_daily"]
    month = pd.to_datetime(cd["trip_date"]).dt.month
    by_month = cd.groupby(month)["trips"].mean()
    st = dd["stations"]
    daily = dd["daily"]
    share_need = daily.groupby("station_id")[["bikes_needed", "docks_needed", "departures"]].sum()
    hourly_shape = (dd["hourly"].groupby(["is_weekend", "hour_of_day"])["departures"].mean()
                    .unstack(0).rename(columns={False: "weekday", True: "weekend"}))
    return {
        "label": CITIES[c]["label"],
        "trips_year": int(cd["trips"].sum()),
        "trips_per_day_mean": float(cd["trips"].mean()),
        "peak_month": int(by_month.idxmax()), "low_month": int(by_month.idxmin()),
        "peak_to_low_ratio": float(by_month.max() / by_month.min()),
        "stations_seen": int(len(st)), "stations_modelled": int(st["is_modelled"].sum()),
        "modelled_share_of_trip_ends": float(st.loc[st["is_modelled"], "trip_ends"].sum() / st["trip_ends"].sum()),
        "bikes_needed_per_day": float(daily.groupby("op_date")["bikes_needed"].sum().mean()),
        "docks_needed_per_day": float(daily.groupby("op_date")["docks_needed"].sum().mean()),
        "need_as_share_of_departures": float(share_need["bikes_needed"].sum() / share_need["departures"].sum()),
        "monthly_trips_per_day": {int(k): float(v) for k, v in by_month.items()},
        "hourly_shape_top_stations": {k: [float(x) for x in hourly_shape[k].to_numpy()] for k in hourly_shape},
        "audit": {k: (int(v) if isinstance(v, (int, np.integer)) else v)
                  for k, v in dd["audit"].iloc[0].to_dict().items()} if len(dd["audit"]) else {},
    }


# ============================================================================ 2. hourly forecast
def conformal_interval(lo_cal, hi_cal, y_cal, lo, hi, level: float = 0.8):
    """Conformalised quantile regression (Romano et al. 2019), split version."""
    scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
    n = len(scores)
    qhat = np.quantile(scores, min(1.0, np.ceil((n + 1) * level) / n))
    return np.maximum(lo - qhat, 0), hi + qhat


def hourly_backtest(c: str, hourly: pd.DataFrame, quick: bool, perturb: bool = False) -> tuple[dict, pd.DataFrame]:
    df = add_hourly_features(hourly, "departures")
    df["date"] = df["ts_hour"].dt.normalize()
    months = FOLD_MONTHS[-3:] if quick else FOLD_MONTHS
    preds = []
    for m in months:
        origin = pd.Timestamp(f"2024-{m:02d}-01")
        end = origin + pd.offsets.MonthBegin(1)
        train = df[(df["date"] < origin) & df["lag168"].notna()]
        test = df[(df["date"] >= origin) & (df["date"] < end)].copy()
        prof = station_hour_profile(train)
        train = train.merge(prof, on=["station_id", "hour_of_day", "is_weekend"], how="left")
        test = test.merge(prof, on=["station_id", "hour_of_day", "is_weekend"], how="left")
        if perturb:
            test = perturb_weather_hourly(test, seed=SEED + m)
        X, y = train[HOURLY_FEATURES], train["departures"]
        point = hgb().fit(X, y)
        noweather = [f for f in HOURLY_FEATURES if f not in HOURLY_WEATHER]
        point_nw = hgb().fit(train[noweather], y)
        test["pred_gbm"] = point.predict(test[HOURLY_FEATURES])
        test["pred_gbm_noweather"] = point_nw.predict(test[noweather])
        if not perturb:
            cal_start = origin - pd.Timedelta(days=CALIB_DAYS)
            fit, cal = train[train["date"] < cal_start], train[train["date"] >= cal_start]
            q_lo = hgb("quantile", 0.1, 200).fit(fit[HOURLY_FEATURES], fit["departures"])
            q_hi = hgb("quantile", 0.9, 200).fit(fit[HOURLY_FEATURES], fit["departures"])
            lo_t, hi_t = q_lo.predict(test[HOURLY_FEATURES]), q_hi.predict(test[HOURLY_FEATURES])
            test["pi_raw_lo"], test["pi_raw_hi"] = np.maximum(lo_t, 0), hi_t
            test["pi_lo"], test["pi_hi"] = conformal_interval(
                q_lo.predict(cal[HOURLY_FEATURES]), q_hi.predict(cal[HOURLY_FEATURES]), cal["departures"].to_numpy(),
                lo_t, hi_t, 0.8)
        test["fold"] = m
        preds.append(test)
        log(c, "hourly fold", m, "train rows", len(train))
    p = pd.concat(preds, ignore_index=True)
    p["pred_seasonal_naive"] = p["lag168"]
    p["pred_yesterday"] = p["lag24"]
    p["pred_mean7"] = p["same_hour_mean7"]
    p["pred_profile"] = p["station_hour_profile"]
    models = ["pred_gbm", "pred_gbm_noweather", "pred_seasonal_naive", "pred_yesterday", "pred_mean7", "pred_profile"]
    y = p["departures"].to_numpy()
    metrics = {k: {"wape": wape(y, p[k]), "mae": mae(y, p[k]), "rmse": rmse(y, p[k])} for k in models}
    out = {"n_test_hours": int(len(p)), "stations": int(p["station_id"].nunique()),
           "test_period": f"{p['date'].min().date()} to {p['date'].max().date()}", "metrics": metrics}
    if perturb:
        return out, p
    # Diebold-Mariano on daily totals of absolute error, GBM vs each baseline.
    p["abs_gbm"] = (p["departures"] - p["pred_gbm"]).abs()
    dm = {}
    for k in models[1:]:
        p[f"abs_{k}"] = (p["departures"] - p[k]).abs()
        de = p.groupby("date")[["abs_gbm", f"abs_{k}"]].sum()
        dm[k] = diebold_mariano(de["abs_gbm"].to_numpy(), de[f"abs_{k}"].to_numpy(), lags=7)
    out["diebold_mariano_vs_gbm"] = dm
    best_base = min(["pred_seasonal_naive", "pred_yesterday", "pred_mean7", "pred_profile"],
                    key=lambda k: metrics[k]["wape"])
    out["best_baseline"] = best_base
    out["gbm_wape_gain_vs_best_baseline"] = 1 - metrics["pred_gbm"]["wape"] / metrics[best_base]["wape"]
    wet = p["day_precip_mm"] > 5
    out["weather_value"] = {
        "wape_with_weather_all": wape(y, p["pred_gbm"]), "wape_without_weather_all": wape(y, p["pred_gbm_noweather"]),
        "wape_with_weather_wet_days": wape(y[wet], p.loc[wet, "pred_gbm"]),
        "wape_without_weather_wet_days": wape(y[wet], p.loc[wet, "pred_gbm_noweather"]),
        "wet_days": int(p.loc[wet, "date"].nunique()),
    }
    out["intervals_80"] = {
        "raw_quantile_coverage": coverage(y, p["pi_raw_lo"], p["pi_raw_hi"]),
        "conformal_coverage": coverage(y, p["pi_lo"], p["pi_hi"]),
        "conformal_mean_width": float((p["pi_hi"] - p["pi_lo"]).mean()),
        "conformal_coverage_by_fold": {int(k): coverage(g["departures"], g["pi_lo"], g["pi_hi"])
                                       for k, g in p.groupby("fold")},
    }
    by_fold = {int(k): {"gbm": wape(g["departures"], g["pred_gbm"]),
                        best_base: wape(g["departures"], g[best_base])} for k, g in p.groupby("fold")}
    out["wape_by_fold"] = by_fold
    return out, p


# ============================================================================ 3. rebalancing
def need_backtest(c: str, daily: pd.DataFrame, target: str, quick: bool, perturb: bool = False) -> pd.DataFrame:
    df = add_daily_features(daily, target)
    df["op_date"] = pd.to_datetime(df["op_date"])
    months = FOLD_MONTHS[-3:] if quick else FOLD_MONTHS
    out = []
    for m in months:
        origin = pd.Timestamp(f"2024-{m:02d}-01")
        end = origin + pd.offsets.MonthBegin(1)
        cal_start = origin - pd.Timedelta(days=CALIB_DAYS)
        ok = df["need_mean28"].notna() & df["need_same_dow_mean4"].notna()
        fit = df[ok & (df["op_date"] < cal_start)]
        cal = df[ok & (df["op_date"] >= cal_start) & (df["op_date"] < origin)]
        test = df[(df["op_date"] >= origin) & (df["op_date"] < end)].copy()
        test = test[test["need_same_dow_mean4"].notna()]
        model = hgb().fit(fit[DAILY_FEATURES], fit[target])
        mu_cal = model.predict(cal[DAILY_FEATURES])
        edges, alphas = estimate_dispersion(cal[target].to_numpy(), mu_cal)
        if perturb:
            test = perturb_weather_daily(test, seed=SEED + m)
        test["mu"] = np.maximum(model.predict(test[DAILY_FEATURES]), 0.05)
        test["alpha"] = lookup_dispersion(test["mu"].to_numpy(), edges, alphas)
        test["static"] = test["need_same_dow_mean4"]
        test["fold"] = m
        out.append(test[["station_id", "op_date", "fold", target, "mu", "alpha", "static", "need_mean7",
                         "departures", "is_holiday"]].rename(columns={target: "need"}))
        log(c, target, "fold", m, "fit rows", len(fit), "alpha bins", np.round(alphas, 3).tolist())
    return pd.concat(out, ignore_index=True)


def evaluate_policies(pred: pd.DataFrame, levels=BUDGET_LEVELS, use_nb: bool = True) -> pd.DataFrame:
    """Shortfall per day for each policy and budget level (budget = level x static plan total)."""
    rows = []
    for day, g in pred.groupby("op_date", sort=True):
        need = g["need"].to_numpy(int)
        static_w = g["static"].to_numpy(float)
        mu = g["mu"].to_numpy(float)
        alpha = g["alpha"].to_numpy(float) if use_nb else np.full(len(g), 1e-6)
        k_max = int(min(600, max(20, np.nanmax(negbin_quantile(0.9999, mu, alpha)) + 2)))
        surv = negbin_survival(mu, alpha, k_max)
        base_total = int(np.round(static_w).sum())
        flat = surv.ravel()
        k = surv.shape[1]
        order = np.lexsort((np.tile(np.arange(k), len(g)), -flat))
        for lvl in levels:
            budget = int(round(base_total * lvl))
            plans = {
                "static": allocate_proportional(static_w, budget),
                "forecast_mean": allocate_proportional(mu, budget),
                "forecast_distribution": np.bincount(order[:min(budget, len(order))] // k, minlength=len(g)),
                "oracle": allocate_oracle(need, budget),
            }
            for name, plan in plans.items():
                sf = shortfall(need, plan)
                rows.append({"op_date": day, "level": lvl, "policy": name, "budget": budget,
                             "shortfall": int(sf.sum()), "stations_short": int((sf > 0).sum()),
                             "need": int(need.sum()), "holiday": bool(g["is_holiday"].any())})
    return pd.DataFrame(rows)


def budget_to_match(curve: pd.DataFrame, policy: str, target_shortfall: float) -> float | None:
    """Smallest budget level at which `policy` reaches `target_shortfall` (linear interpolation)."""
    s = curve[curve["policy"] == policy].sort_values("level")
    lv, sf = s["level"].to_numpy(), s["shortfall"].to_numpy()
    for i in range(1, len(lv)):
        if sf[i] <= target_shortfall <= sf[i - 1]:
            w = (sf[i - 1] - target_shortfall) / max(sf[i - 1] - sf[i], 1e-9)
            return float(lv[i - 1] + w * (lv[i] - lv[i - 1]))
    return None


def summarise_policies(ev: pd.DataFrame, pred: pd.DataFrame) -> dict:
    at1 = ev[ev["level"] == 1.0].pivot_table(index="op_date", columns="policy", values="shortfall")
    need = ev[(ev["level"] == 1.0) & (ev["policy"] == "static")].set_index("op_date")["need"]
    curve = ev.groupby(["level", "policy"])["shortfall"].mean().reset_index()
    res = {
        "test_days": int(len(at1)),
        "stations": int(pred["station_id"].nunique()),
        "need_per_day": float(need.mean()),
        "shortfall_per_day": {p: float(at1[p].mean()) for p in at1.columns},
        "service_level": {p: float(1 - at1[p].sum() / need.sum()) for p in at1.columns},
        "stations_short_per_day": ev[ev["level"] == 1.0].groupby("policy")["stations_short"].mean().to_dict(),
        "reduction_vs_static": {
            p: block_bootstrap_ci(at1["static"].to_numpy(), at1[p].to_numpy()) for p in
            ["forecast_mean", "forecast_distribution", "oracle"]},
        "avoided_shortfall_per_day": float(at1["static"].mean() - at1["forecast_distribution"].mean()),
        "budget_curve": {p: {float(r.level): float(r.shortfall) for r in curve[curve.policy == p].itertuples()}
                         for p in curve["policy"].unique()},
    }
    target = res["shortfall_per_day"]["static"]
    lvl = budget_to_match(curve, "forecast_distribution", target)
    res["budget_needed_for_static_service"] = lvl
    res["bikes_saved_per_day_at_same_service"] = (
        None if lvl is None else float((1 - lvl) * ev[(ev.level == 1.0) & (ev.policy == "static")]["budget"].mean()))
    # Point accuracy of the station-day forecasts.
    y = pred["need"].to_numpy()
    res["point_accuracy"] = {"wape_forecast": wape(y, pred["mu"]), "wape_static": wape(y, pred["static"]),
                             "wape_mean7": wape(y, pred["need_mean7"])}
    lo, hi = negbin_quantile(0.1, pred["mu"], pred["alpha"]), negbin_quantile(0.9, pred["mu"], pred["alpha"])
    lo_p, hi_p = negbin_quantile(0.1, pred["mu"], 1e-6), negbin_quantile(0.9, pred["mu"], 1e-6)
    pit = pit_values(y, pred["mu"].to_numpy(), pred["alpha"].to_numpy())
    hist, _ = np.histogram(pit, bins=10, range=(0, 1))
    res["calibration"] = {"nb_coverage_80": coverage(y, lo, hi), "poisson_coverage_80": coverage(y, lo_p, hi_p),
                          "pit_histogram_deciles": (hist / hist.sum()).round(4).tolist()}
    by_fold = ev[ev.level == 1.0].assign(month=lambda x: pd.to_datetime(x.op_date).dt.month)
    res["reduction_by_month"] = {
        int(mth): float(1 - g[g.policy == "forecast_distribution"].shortfall.sum() / g[g.policy == "static"].shortfall.sum())
        for mth, g in by_fold.groupby("month")}
    return res


def tier_breakdown(pred: pd.DataFrame, stations: pd.DataFrame) -> dict:
    """Where the gain comes from: shortfall by station activity tier at the 1.0x budget."""
    rows = []
    for day, g in pred.groupby("op_date"):
        need = g["need"].to_numpy(int)
        budget = int(np.round(g["static"]).sum())
        surv = negbin_survival(g["mu"].to_numpy(), g["alpha"].to_numpy(),
                               int(min(600, max(20, np.nanmax(negbin_quantile(0.9999, g["mu"], g["alpha"])) + 2))))
        st = shortfall(need, allocate_proportional(g["static"].to_numpy(), budget))
        fd = shortfall(need, allocate_greedy(surv, budget))
        rows.append(pd.DataFrame({"station_id": g["station_id"].to_numpy(), "static": st, "forecast": fd}))
    r = pd.concat(rows).merge(stations[["station_id", "activity_tier"]], on="station_id", how="left")
    t = r.groupby("activity_tier")[["static", "forecast"]].sum()
    return {k: {"static": int(v.static), "forecast": int(v.forecast),
                "reduction": float(1 - v.forecast / v.static) if v.static else None} for k, v in t.iterrows()}


def station_table(pred: pd.DataFrame, stations: pd.DataFrame, target: str) -> pd.DataFrame:
    g = pred.groupby("station_id").agg(need_mean=("need", "mean"), static_mean=("static", "mean"),
                                       mu_mean=("mu", "mean"), need_p90=("need", lambda s: s.quantile(0.9)))
    g = g.reset_index().merge(stations[["station_id", "station_name", "lat", "lng", "activity_tier"]],
                              on="station_id", how="left")
    g["target"] = target
    return g


# ============================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "warehouse" / "bikeshare.duckdb"))
    ap.add_argument("--quick", action="store_true", help="last three folds only (CI / smoke test)")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    a = ap.parse_args()
    global OUT
    OUT = Path(a.out)
    OUT.mkdir(exist_ok=True)
    data = load(Path(a.db))
    results: dict = {"generated": time.strftime("%Y-%m-%d"), "year": 2024, "cities": {},
                     "settings": {"fold_months": FOLD_MONTHS, "calibration_days": CALIB_DAYS,
                                  "top_stations_hourly": TOP_STATIONS_HOURLY, "budget_levels": BUDGET_LEVELS,
                                  "day_start_hour": 4}}
    station_rows, curves, daily_series, hourly_examples = [], [], [], []
    for c, dd in data.items():
        log("=== city", c)
        r: dict = {"profile": demand_profile(c, dd)}
        r["weather_glm"] = weather_glm(dd["city_daily"])
        hres, hp = hourly_backtest(c, dd["hourly"], a.quick)
        r["hourly_forecast"] = hres
        # One example week for the dashboard: busiest station, first full week of July (or last fold).
        busiest = dd["stations"].sort_values("trip_ends", ascending=False)["station_id"].iloc[0]
        wk = hp[(hp.station_id == busiest)].sort_values("ts_hour")
        start = pd.Timestamp("2024-07-08") if (wk["ts_hour"] >= "2024-07-08").any() and (wk["ts_hour"] < "2024-07-15").any() \
            else wk["ts_hour"].dt.normalize().min()
        wk = wk[(wk.ts_hour >= start) & (wk.ts_hour < start + pd.Timedelta(days=7))]
        hourly_examples.append(wk[["ts_hour", "departures", "pred_gbm", "pi_lo", "pi_hi", "pred_seasonal_naive"]]
                               .assign(city=c, station_id=busiest))
        hp_robust, _ = hourly_backtest(c, dd["hourly"], a.quick, perturb=True)
        r["robustness"] = {"hourly_wape_with_weather_forecast_error": hp_robust["metrics"]["pred_gbm"]["wape"]}
        r["rebalancing"] = {}
        for target in ("bikes_needed", "docks_needed"):
            pred = need_backtest(c, dd["daily"], target, a.quick)
            ev = evaluate_policies(pred)
            s = summarise_policies(ev, pred)
            s["by_tier"] = tier_breakdown(pred, dd["stations"])
            # Robustness
            ev_pois = evaluate_policies(pred, levels=[1.0], use_nb=False)
            pois = ev_pois.pivot_table(index="op_date", columns="policy", values="shortfall")
            s["robust_poisson_instead_of_nb"] = block_bootstrap_ci(pois["static"].to_numpy(),
                                                                   pois["forecast_distribution"].to_numpy())
            pred_noisy = need_backtest(c, dd["daily"], target, a.quick, perturb=True)
            evn = evaluate_policies(pred_noisy, levels=[1.0]).pivot_table(index="op_date", columns="policy",
                                                                          values="shortfall")
            s["robust_weather_forecast_error"] = block_bootstrap_ci(evn["static"].to_numpy(),
                                                                    evn["forecast_distribution"].to_numpy())
            noh = ev[(ev.level == 1.0) & ~ev.holiday].pivot_table(index="op_date", columns="policy", values="shortfall")
            s["robust_excluding_holidays"] = block_bootstrap_ci(noh["static"].to_numpy(),
                                                                noh["forecast_distribution"].to_numpy())
            r["rebalancing"][target] = s
            curves.append(ev.groupby(["level", "policy"])["shortfall"].mean().reset_index().assign(city=c, target=target))
            station_rows.append(station_table(pred, dd["stations"], target).assign(city=c))
            daily_series.append(ev[ev.level == 1.0].pivot_table(index="op_date", columns="policy", values="shortfall")
                                .reset_index().assign(city=c, target=target))
            log(c, target, "reduction", s["reduction_vs_static"]["forecast_distribution"])
        results["cities"][c] = r

    if len(results["cities"]) == 2:
        n, t = results["cities"]["nyc"], results["cities"]["toronto"]
        results["comparison"] = {
            k: {"nyc": f(n), "toronto": f(t)} for k, f in {
                "trips_per_day": lambda x: x["profile"]["trips_per_day_mean"],
                "peak_to_low_month": lambda x: x["profile"]["peak_to_low_ratio"],
                "heavy_rain_effect": lambda x: x["weather_glm"]["effects"]["rain_heavy"]["pct"],
                "temp_5_vs_22": lambda x: x["weather_glm"]["effects"]["temp_5_vs_22"]["ratio"],
                "hourly_wape_gbm": lambda x: x["hourly_forecast"]["metrics"]["pred_gbm"]["wape"],
                "bike_shortfall_reduction": lambda x: x["rebalancing"]["bikes_needed"]["reduction_vs_static"][
                    "forecast_distribution"]["point"],
                "dock_shortfall_reduction": lambda x: x["rebalancing"]["docks_needed"]["reduction_vs_static"][
                    "forecast_distribution"]["point"],
                "need_share_of_departures": lambda x: x["profile"]["need_as_share_of_departures"],
            }.items()}

    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float))
    pd.concat(curves).to_csv(OUT / "budget_curves.csv", index=False)
    pd.concat(daily_series).to_csv(OUT / "daily_shortfall.csv", index=False)
    pd.concat(hourly_examples).to_csv(OUT / "hourly_example_week.csv", index=False)
    st = pd.concat(station_rows)
    st.round(3).to_csv(OUT / "station_plan_summary.csv", index=False)
    pd.concat([d["city_daily"] for d in data.values()]).to_csv(OUT / "city_daily.csv", index=False)
    log("wrote", OUT / "results.json")


if __name__ == "__main__":
    main()
