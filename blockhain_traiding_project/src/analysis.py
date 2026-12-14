"""Метрики относительно внесённого капитала: комиссии входа тоже входят в доходность."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ROOT
from src.strategy import Params, run_strategy


def nav_frame(result, capital: float) -> pd.DataFrame:
    frame = pd.DataFrame(result.balances, index=pd.DatetimeIndex(result.timestamps, name="timestamp"))
    frame["nav"] = frame.sum(axis=1)
    peaks = np.maximum.accumulate(np.r_[capital, frame["nav"].to_numpy()])[1:]
    frame["drawdown"] = frame["nav"] / peaks - 1
    return frame


def metrics(strategy, result, capital: float) -> dict:
    frame = nav_frame(result, capital)
    nav = frame["nav"]
    days = (nav.index[-1] - nav.index[0]).total_seconds() / 86400
    daily = nav.resample("1D").last()
    returns = daily.pct_change()
    returns.iloc[0] = daily.iloc[0] / capital - 1
    std = returns.std(ddof=1)
    ledger = result.execution_records or []
    costs = sum(x.fee_paid for x in ledger)
    liquidation_count = 0 if "PERP" not in result.balances[0] else strategy.get_entity("PERP").liquidations
    min_alpha = None
    if "PERP" in frame:
        alphas = frame["PERP"] / nav
        # Финальная закрытая позиция имеет alpha=0 и не характеризует запас маржи.
        active = [abs(s["PERP"].size) > 0 for s in result.internal_states]
        min_alpha = float(alphas.loc[active].min())
    return {"net_pnl": float(nav.iloc[-1] - capital), "return_pct": float((nav.iloc[-1] / capital - 1) * 100),
            "annualized_pct": float(((nav.iloc[-1] / capital) ** (365 / days) - 1) * 100),
            "sharpe_zero": float(returns.mean() / std * np.sqrt(365)) if std > 1e-12 else None,
            "max_drawdown_pct": float(-frame["drawdown"].min() * 100),
            "execution_costs": float(costs), "gas_costs": strategy.gas_paid,
            "total_costs": float(costs + strategy.gas_paid),
            "turnover_initial_capital": float(sum(x.traded_notional for x in ledger) / capital),
            "rebalances": getattr(strategy, "rebalances", 0), "liquidations": liquidation_count,
            "funding_received": getattr(strategy.get_entity("PERP"), "funding_received", 0.0)
                if "PERP" in frame else 0.0,
            "min_alpha": min_alpha}


def experiment(market, params, name, directory, lending=False):
    strategy, result = run_strategy(market, params, lending)
    stats = metrics(strategy, result, params.capital)
    directory.mkdir(parents=True, exist_ok=True)
    nav_frame(result, params.capital).to_csv(directory / f"{name}_nav.csv")
    pd.DataFrame([asdict(x) for x in result.execution_records or []],
        columns=["timestamp", "entity", "action", "traded_notional", "fee_paid"]).to_csv(directory / f"{name}_trades.csv", index=False)
    if hasattr(strategy, "decisions"):
        pd.DataFrame(strategy.decisions, columns=["timestamp", "alpha_before"]).to_csv(directory / f"{name}_resets.csv", index=False)
    return stats


def run_analysis(market, config):
    market = market.loc[pd.to_datetime(config["train_start"], utc=True):
                        pd.to_datetime(config["test_end"], utc=True)]
    params = Params(capital=config["initial_balance"], alpha=config["target_alpha"],
                    spot_cost=config["spot_fee"] + config["slippage"],
                    perp_cost=config["perp_fee"] + config["slippage"],
                    gas=config["gas_per_operation"], maintenance=config["maintenance_margin_rate"])
    split = pd.Timestamp(config["split"], tz="UTC")
    train, test = market.loc[market.index < split], market.loc[market.index >= split]
    if len(train) < 2 or len(test) < 2:
        raise ValueError("Train and test must each contain at least two hourly observations")
    output = ROOT / "results"
    candidates = []
    for width in config["band_half_widths"]:
        stats = experiment(train, replace(params, half_width=width), f"band_{width:.2f}", output / "calibration")
        candidates.append({"half_width": width, **stats})
    calibration = pd.DataFrame(candidates)
    calibration.to_csv(output / "calibration.csv", index=False)
    feasible = calibration.loc[(calibration.liquidations == 0) & (calibration.max_drawdown_pct <= 5)]
    if feasible.empty:
        raise ValueError("No band satisfies the training constraints")
    selected = float(feasible.sort_values(["net_pnl", "half_width"], ascending=[False, True]).iloc[0].half_width)
    params = replace(params, half_width=selected)
    rows = []
    for period, frame in [("train", train), ("test", test)]:
        for name, p, lending in [("band", params, False),
                                  ("static", replace(params, half_width=None), False),
                                  ("lending", params, True)]:
            stats = experiment(frame, p, name, output / period, lending)
            rows.append({"period": period, "strategy": name, **stats})
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "metrics.csv", index=False)
    sensitivity = []
    for multiplier in [0.5, 1.0, 2.0]:
        p = replace(params, spot_cost=params.spot_cost * multiplier,
                    perp_cost=params.perp_cost * multiplier, gas=params.gas * multiplier)
        stats = experiment(test, p, f"cost_x{multiplier:.1f}", output / "sensitivity")
        sensitivity.append({"cost_multiplier": multiplier, **stats})
    pd.DataFrame(sensitivity).to_csv(output / "cost_sensitivity.csv", index=False)
    metadata = {"fractal_version": "1.4.0", "python_version": platform.python_version(),
                "platform": platform.platform(), "selected_half_width": selected,
                "params": asdict(params), "calibration_objective": "max training net PnL subject to no liquidation and max drawdown <= 5%; tie: narrower band",
                "train_rows": len(train), "test_rows": len(test),
                "train_start": str(train.index[0]), "train_end": str(train.index[-1]),
                "test_start": str(test.index[0]), "test_end": str(test.index[-1])}
    (output / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    create_plots(market, split, selected, params)
    return summary, metadata


def create_plots(market, split, selected, params):
    figures = ROOT / "reports/figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.2})
    colors = {"band": "#166c82", "static": "#c25d36", "lending": "#64744d"}
    labels = {"band": "Коридор залога", "static": "Статическая пара", "lending": "Aave USDC (модель)"}
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True, layout="constrained")
    for name in colors:
        frame = pd.read_csv(ROOT / f"results/test/{name}_nav.csv", index_col=0, parse_dates=True)
        axes[0].plot(frame.index, (frame.nav / params.capital - 1) * 100, color=colors[name], label=labels[name])
        axes[1].plot(frame.index, -frame.drawdown * 100, color=colors[name])
    axes[0].set_ylabel("Доходность, %")
    axes[1].set_ylabel("Просадка, %")
    axes[0].legend(loc="best", fontsize=8)
    fig.savefig(figures / "test_performance.png", dpi=180)
    plt.close(fig)
    test = market.loc[split:]
    fig, axes = plt.subplots(2, 1, figsize=(8, 4), sharex=True, layout="constrained")
    axes[0].plot(test.index, test.spot / 1000, color="#33475b", linewidth=0.9)
    axes[0].set_ylabel("BTC, тыс. USDT")
    daily_funding = test.funding_rate.resample("1D").sum() * 100
    axes[1].bar(daily_funding.index, daily_funding, color="#166c82", width=1)
    axes[1].set_ylabel("Funding за день, %")
    fig.savefig(figures / "market.png", dpi=180)
    plt.close(fig)
    frame = pd.read_csv(ROOT / "results/test/band_nav.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(8, 2.4), layout="constrained")
    alpha = frame.PERP / frame.nav
    ax.plot(frame.index[:-1], alpha.iloc[:-1], color=colors["band"], linewidth=1)
    for val in [params.alpha - selected, params.alpha, params.alpha + selected]:
        ax.axhline(val, color="#8c98a2", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Доля залога α")
    fig.savefig(figures / "collateral.png", dpi=180)
    plt.close(fig)
