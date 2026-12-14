"""Проверки экономического смысла: капитал, funding, залог и отсутствие будущих ставок."""
import pandas as pd
import pytest

from src.data import align_lending, load_market
from src.strategy import Params, run_strategy
from src.analysis import metrics


def market(prices=(100, 100, 100), rates=None, highs=None):
    index = pd.date_range("2024-01-01", periods=len(prices), freq="h", tz="UTC")
    return pd.DataFrame({"spot": prices, "mark": prices,
        "previous_mark_high": highs if highs is not None else (100,) * len(prices),
        "funding_rate": rates if rates is not None else (0,) * len(prices), "lending_rate": 0}, index=index)


def frictionless(**kwargs):
    return Params(spot_cost=0, perp_cost=0, gas=0, **kwargs)


def test_price_risk_cancels_without_funding_or_costs():
    # Меняется цена; обе ноги вместе сохраняют первоначальный капитал.
    p = frictionless(half_width=None)
    _, result = run_strategy(market((100, 110, 90)), p)
    assert [sum(x.values()) for x in result.balances] == pytest.approx([p.capital] * 3)


@pytest.mark.parametrize("rate", [0.001, -0.001])
def test_funding_sign_and_no_payment_before_entry(rate):
    p = frictionless(half_width=None)
    s, result = run_strategy(market(rates=(0.5, rate, rate)), p)
    # 60 BTC по 100, два платежа. Первый funding не зачисляется новой позиции.
    assert sum(result.balances[-1].values()) == pytest.approx(10000 + 6000 * rate * 2)
    assert s.get_entity("PERP").funding_received == pytest.approx(6000 * rate * 2)


def test_initial_and_final_execution_costs_are_charged():
    p = Params(half_width=None)
    s, result = run_strategy(market(), p)
    assert sum(result.balances[-1].values()) < p.capital
    # При неизменных ценах убыток в точности равен всем явным издержкам.
    stats = metrics(s, result, p.capital)
    assert -stats["net_pnl"] == pytest.approx(stats["total_costs"])


def test_rebalance_is_self_financing_and_preserves_hedge():
    p = frictionless(half_width=0.1)
    s, result = run_strategy(market((100, 125, 100, 100)), p)
    assert s.rebalances > 0
    assert [sum(x.values()) for x in result.balances] == pytest.approx([10000] * 4)
    for state in result.internal_states:
        assert state["SPOT"].amount + state["PERP"].size == pytest.approx(0, abs=1e-10)


def test_intrabar_liquidation_even_if_hourly_price_recovers():
    p = frictionless(half_width=None)
    s, result = run_strategy(market(highs=(100, 180, 100)), p)
    assert s.get_entity("PERP").liquidations == 1
    assert sum(result.balances[-1].values()) == pytest.approx(6000)
    assert s.stopped


def test_shock_is_not_hidden_by_rebalance_or_new_capital():
    p = frictionless(half_width=0.1)
    s, result = run_strategy(market((100, 200, 200)), p)
    assert s.get_entity("PERP").liquidations == 1
    assert s.rebalances == 0
    assert result.internal_states[-1]["PERP"].size == 0


def test_lending_uses_only_rate_published_before_interval():
    stamps = pd.date_range("2024-01-01 01:00", periods=2, freq="h", tz="UTC")
    history = pd.DataFrame({"timestamp": ["2023-12-31T23:00Z", "2024-01-01T00:30Z"],
                            "apyBase": [1, 100]})
    aligned = align_lending(stamps, history)
    assert aligned.apyBase.tolist() == [1, 100]


def test_lending_does_not_accrue_before_deposit():
    data = market()
    data["lending_rate"] = 0.01
    p = frictionless()
    _, result = run_strategy(data, p, lending=True)
    assert sum(result.balances[-1].values()) == pytest.approx(10000 * 1.01**2)


def test_real_snapshot_has_complete_grid_and_actual_funding():
    frame = load_market()
    assert len(frame) == 8784
    assert (frame.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert not frame.isna().any().any()
    assert (frame.funding_rate < 0).any()
