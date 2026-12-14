"""Управление залогом basis-пары и модель депозита в fractal-defi."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from fractal.core.base import Action, ActionToTake, BaseStrategy, BaseStrategyParams, NamedEntity, Observation
from fractal.core.entities import (
    SimpleLendingEntity, SimpleLendingGlobalState,
    SimplePerpEntity, SimplePerpGlobalState,
    SimpleSpotExchange, SimpleSpotExchangeGlobalState,
)


@dataclass
class MarketPerpState(SimplePerpGlobalState):
    previous_high: float = 0.0


class ConservativePerp(SimplePerpEntity):
    """Проверяет ликвидацию шорта по максимуму уже завершившегося часа."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.liquidations = 0
        self.funding_received = 0.0

    def update_state(self, state: MarketPerpState) -> None:
        # Никаких решений по future high: на момент проверки этот час уже закончился.
        intrabar = self.size < 0 and state.previous_high >= self.liquidation_price
        if intrabar:
            self._wipe()  # Консервативная конвенция SimplePerp: весь perp-счёт потерян.
            self.liquidations += 1
        size_before = self.size
        self.funding_received -= size_before * state.mark_price * state.funding_rate
        super().update_state(state)
        if size_before != 0 and self.size == 0:
            self.liquidations += 1


@dataclass
class Params(BaseStrategyParams):
    capital: float = 10000
    alpha: float = 0.4
    half_width: float | None = 0.15
    spot_cost: float = 0.0015
    perp_cost: float = 0.001
    gas: float = 2.0
    maintenance: float = 0.02

    def __post_init__(self):
        if self.capital <= 2 * self.gas or not 0 < self.alpha < 1:
            raise ValueError("Capital must cover gas; alpha must be between 0 and 1")
        if self.half_width is not None and not 0 < self.half_width < min(self.alpha, 1 - self.alpha):
            raise ValueError("Band must lie strictly inside (0, 1)")
        if not 0 < self.maintenance < 1 or self.gas < 0:
            raise ValueError("Invalid maintenance margin or gas")
        if not 0 <= self.spot_cost < 1 or not 0 <= self.perp_cost < 1:
            raise ValueError("Execution cost rates must be between 0 and 1")


def act(entity: str, action: str, **kwargs) -> ActionToTake:
    return ActionToTake(entity, Action(action, kwargs))


class BandBasis(BaseStrategy[Params]):
    """Купи BTC, открой равный шорт; при выходе alpha из коридора пересобери пару."""
    def set_up(self) -> None:
        p = self._params
        self.register_entity(NamedEntity("SPOT", SimpleSpotExchange(trading_fee=p.spot_cost)))
        self.register_entity(NamedEntity("PERP", ConservativePerp(trading_fee=p.perp_cost,
                                                                max_leverage=1 / p.maintenance)))
        self.started = False
        self.stopped = False
        self.rebalances = 0
        self.gas_paid = 0.0
        self.decisions = []
        self.end_time = None
        self.current_time = None

    def step(self, observation):
        self.current_time = observation.timestamp
        return super().step(observation)

    def pay_gas(self):
        self.gas_paid += self._params.gas
        return act("SPOT", "withdraw", amount_in_notional=self._params.gas)

    def open_pair(self):
        # Callable-аргументы Fractal вычисляет перед действием, после предыдущих сделок.
        def margin(s):
            return s.get_entity("SPOT").internal_state.cash * s._params.alpha
        return [self.pay_gas(), act("PERP", "deposit", amount_in_notional=margin),
                act("SPOT", "withdraw", amount_in_notional=margin),
                act("SPOT", "buy", amount_in_notional=lambda s: s.get_entity("SPOT").internal_state.cash),
                act("PERP", "open_position", amount_in_product=lambda s: -s.get_entity("SPOT").internal_state.amount)]

    def close_pair(self):
        # Сначала деньги поступают на SPOT, затем та же сумма списывается с PERP.
        return [act("PERP", "close_position"),
                act("SPOT", "sell", amount_in_product=lambda s: s.get_entity("SPOT").internal_state.amount),
                act("SPOT", "deposit", amount_in_notional=lambda s: s.get_entity("PERP").balance),
                act("PERP", "withdraw", amount_in_notional=lambda s: s.get_entity("PERP").balance)]

    def predict(self):
        if self.stopped:
            return []
        if not self.started:
            self.started = True
            return [act("SPOT", "deposit", amount_in_notional=self._params.capital)] + self.open_pair()
        perp, spot = self.get_entity("PERP"), self.get_entity("SPOT")
        if self.current_time == self.end_time or perp.liquidations:
            # После ликвидации закрываем оставшийся spot; капитал заново не вносим.
            self.stopped = True
            return self.close_pair() + [self.pay_gas()]
        alpha = perp.balance / (perp.balance + spot.balance)
        width = self._params.half_width
        if width is not None and abs(alpha - self._params.alpha) > width:
            self.rebalances += 1
            self.decisions.append({"timestamp": str(self.current_time), "alpha_before": alpha})
            return self.close_pair() + self.open_pair()
        return []


class PassiveLending(BaseStrategy[Params]):
    def set_up(self):
        self.register_entity(NamedEntity("LENDING", SimpleLendingEntity()))
        self.started = False
        self.end_time = None
        self.current_time = None
        self.gas_paid = 0.0

    def step(self, observation):
        self.current_time = observation.timestamp
        return super().step(observation)

    def predict(self):
        if not self.started:
            self.started = True
            self.gas_paid += self._params.gas
            return [act("LENDING", "deposit", amount_in_notional=self._params.capital - self._params.gas)]
        if self.current_time == self.end_time:
            self.gas_paid += self._params.gas
            return [act("LENDING", "withdraw", amount_in_notional=self._params.gas)]
        return []


def observations(market: pd.DataFrame, lending: bool = False):
    for i, (timestamp, row) in enumerate(market.iterrows()):
        if lending:
            states = {"LENDING": SimpleLendingGlobalState(collateral_price=1, debt_price=1,
                       lending_rate=0 if i == 0 else row.lending_rate, borrowing_rate=0)}
        else:
            states = {"SPOT": SimpleSpotExchangeGlobalState(close=row.spot),
                      "PERP": MarketPerpState(mark_price=row.mark,
                           funding_rate=0 if i == 0 else row.funding_rate,
                           previous_high=0 if i == 0 else row.previous_mark_high)}
        yield Observation(timestamp=timestamp.to_pydatetime(), states=states)


def run_strategy(market: pd.DataFrame, params: Params, lending: bool = False):
    strategy = PassiveLending(params=params) if lending else BandBasis(params=params)
    strategy.end_time = market.index[-1]

    result = strategy.run(list(observations(market, lending)))
    return strategy, result
