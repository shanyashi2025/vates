import math
import pandas as pd
import warnings
from collections.abc import Mapping
from typing import Self, Literal

from vates._core import ProjModelEngine, time_synchronized
from vates.finmath import BlackScholesCalculator
from vates.alm.econs import Currency, EquityIndex, YieldCurve
from vates.alm.assets.equity_option import EquityOption


@time_synchronized("model_engine")
class EquityOptionBuilder:
    """
    Builder for creating and initializing EquityOption objects.
    """

    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`

    def __init__(
        self,
        model_engine: ProjModelEngine,
        asset_id: str,
        currency: Currency,
        call_put: Literal["call", "put"],
        exercise_date: pd.Period,
        qty: float,
        stock_price: float,
        strike_price: float,
        equity_index: EquityIndex,
        index_return_kind: Literal["total", "price"],
        risk_free_yield_curve: YieldCurve,
        entry_date: pd.Period | None = None,
        measure_to_attr: Mapping[str, str] | None = None,
        price: float | None = None,
        volatility: float| None = None,
        q: float = 0.0,
        output_variable_tag: str = "equity_option",
        output_variable_name_overrides: Mapping[str, str] | None = None,
        **kwargs
    ):
        """
        Initialize a EquityOptionBuilder with all required parameters.

        Args:
            model: Model object.
            asset_id (str): Asset identifier.
            measure_to_attr (Mapping[str, str]): Mapping of measure to named attribute.
            currency (Currency): Asset currency.
            entry_date (pd.Period | None): Entry date; defaults to the period at initialization.
            call_put (Literal["call", "put"]): Call or put option.
            exercise_date (pd.Period): Option exercise date.
            qty (float): Number of units, +ve/-ve represents long/short position.
            price (float): Option price (market value).
            stock_price (float): Underlying stock price.
            strike_price (float): Strike price.
            equity_index (EquityIndex): Associated equity index.
            index_return_kind (Literal["total", "price"]): Return series used to update the underlying stock price:
                "total" (total return) or "price" (price return).
            risk_free_yield_curve (YieldCurve): Risk-free curve.
            volatility (float): Annualized volatility of the underlying (standard deviation of log returns).
            q (float): Continuous annual dividend yield, defaults to 0.0.
        """
        self.model_engine: ProjModelEngine = model_engine
        self.asset_id: str = asset_id
        self.measure_to_attr: Mapping[str, str] | None = measure_to_attr
        self.currency: Currency = currency
        self.entry_date: pd.Period | None = entry_date
        self.call_put: Literal["call", "put"] = call_put
        self.exercise_date: pd.Period = exercise_date
        self.exercise_ym: pd.Period = pd.Period(exercise_date, freq="M")
        self.qty: float = qty
        self.stock_price: float = stock_price
        self.strike_price: float = strike_price
        self.equity_index: EquityIndex = equity_index
        self.index_return_kind: Literal["total", "price"] = index_return_kind
        self.rf_curve: YieldCurve = risk_free_yield_curve
        self.q: float = q
        if self.os_term_m <= 0:
            raise ValueError(f"'{self.asset_id}': has already expired, can not be built.")

        self.price: float | None = price
        self.volatility: float | None = volatility
        self.output_variable_tag: str = output_variable_tag
        self.output_variable_name_overrides: Mapping[str, str] | None = output_variable_name_overrides
        self.kwargs = kwargs

    @property
    def os_term_m(self) -> int:
        return (self.exercise_ym - self.period).n

    def calculate_market_price(self) -> Self:
        """
        Calculate the market price using the annualized volatility.
        """
        volatility = self.volatility
        if volatility is None or math.isnan(volatility):
            raise ValueError(f"'{self.asset_id}': volatility is not yet set.")
        self.price = BlackScholesCalculator.price(
            call_put=self.call_put, s=self.stock_price, k=self.strike_price,
            r=math.log(1 + self.rf_curve.spot[self.os_term_m]),
            q=self.q, sigma=volatility, tau=self.os_term_m / 12
        )
        return self

    def build(self, pipeline: list[str] | None = None) -> EquityOption:
        pipeline = pipeline or []
        if not isinstance(pipeline, list):
            raise TypeError(f"'{self.asset_id}': invalid type of pipeline {type(pipeline)}, expected 'list'")

        for step in pipeline:
            name = step.lower()
            if name in ('calculate_market_price', 'market_price'):
                self.calculate_market_price()
            else:
                warnings.warn(f"{type(self).__name__}: '{name}' is ignored as no method matches.")

        if self.price is None or math.isnan(self.price):
            raise ValueError(f"'{self.asset_id}': price is not yet set.")

        return EquityOption(
            model_engine=self.model_engine,
            asset_id=self.asset_id,
            measure_to_attr=self.measure_to_attr,
            currency=self.currency,
            entry_date=self.entry_date,
            call_put=self.call_put,
            exercise_date=self.exercise_date,
            qty=self.qty,
            price=self.price,
            stock_price=self.stock_price,
            strike_price=self.strike_price,
            equity_index=self.equity_index,
            index_return_kind=self.index_return_kind,
            risk_free_yield_curve=self.rf_curve,
            volatility=self.volatility,
            q=self.q,
            output_variable_tag=self.output_variable_tag,
            output_variable_name_overrides=self.output_variable_name_overrides,
            **self.kwargs
        )