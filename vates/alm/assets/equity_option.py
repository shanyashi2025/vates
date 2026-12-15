import math
import pandas as pd
import warnings
from collections.abc import Mapping
from typing import Literal, Self

from vates._core import ProjModelEngine, TDimVariable, make_proj_variable
from vates.global_conf import GLOBAL_CHECK_MODE, CheckMode
from vates.utils import transition, maybe_raise_on_compare
from vates.finmath import BlackScholesCalculator, Greeks
from vates.alm.econs import Currency, EquityIndex, YieldCurve
from vates.alm.assets.asset_base import BaseAsset, AssetPhase


class EquityOption(BaseAsset):
    """
    Represents an equity option asset.

    Attributes:
        _call_put (Literal["call", "put"]): Call or put option.
        _exercise_date (pd.Period): Option exercise date.
        _price (float): Option price (market value).
        _stock_price (float): Underlying stock price.
        _strike_price (float): Strike price.
        _equity_index (EquityIndex): Associated equity index.
        _index_return_kind (Literal["total", "price"]): Return series used to update the underlying stock price.
        _rf_curve (YieldCurve): Risk-free curve.
        volatility (float): Annualized volatility of the underlying (standard deviation of log returns).
        q (float): Dividend yield assumption (continuously compounded).
    """
    __slots__ = ('_qty', '_call_put', '_exercise_date', '_exercise_ym', '_price', '_stock_price', '_strike_price', '_equity_index',
                 '_index_return_kind', '_rf_curve', '_volatility', '_cash_flow', '_payoff', '_purchase_amount', '_sale_proceeds',
                 'tdv_qty_bd', 'tdv_qty_ad', 'tdv_cash_flow', 'tdv_payoff', 'tdv_stock_price', 'tdv_price',
                 'tdv_volatility', 'tdv_q', 'q',
                 'tdv_market_value_bd', 'tdv_market_value_ad', 'tdv_purchase_amount', 'tdv_sale_proceeds',)

    def __init__(
        self,
        *,
        call_put: Literal["call", "put"],
        exercise_date: pd.Period,
        price: float,
        stock_price: float,
        strike_price: float,
        equity_index: EquityIndex,
        index_return_kind: Literal["total", "price"],
        risk_free_yield_curve: YieldCurve,
        volatility: float | None = None,
        q: float = 0.0,
        model_engine: ProjModelEngine | None = None,
        asset_id: str = "",
        qty: float = 1.0,
        currency: Currency | None = None,
        attr_aliases: Mapping[str, str] | None = None,
        entry_date: pd.Period | None = None,
        **kwargs
    ):
        """
        Initialize an EquityOption asset.

        Args:
            asset_id (str): Asset identifier.
            qty (float): Number of units, +ve/-ve represents long/short position.
            currency (Currency): Asset currency.
            call_put (Literal["call", "put"]): Call or put option.
            exercise_date (pd.Period): Option exercise date.
            price (float): Option price (market value).
            stock_price (float): Underlying stock price.
            strike_price (float): Strike price.
            equity_index (EquityIndex): Associated equity index.
            index_return_kind (Literal["total", "price"]): Return series used to update the underlying stock price:
                "total" (total return) or "price" (price return).
            risk_free_yield_curve (YieldCurve): Risk-free curve.
            volatility (float): Annualized volatility of the underlying (standard deviation of log returns).
            q (float): Continuous annual dividend yield, defaults to 0.0.
            attr_aliases (Mapping[str, str]): Mapping of alias to named attribute.
            entry_date (pd.Period | None): Entry date; defaults to the period at initialization.
            require_validation (bool): True to perform initial validation.
        """
        super().__init__(model_engine=model_engine, asset_id=asset_id, entry_date=entry_date, currency=currency,
                         attr_aliases=attr_aliases, **kwargs)
        self._qty: float = qty
        self._call_put: Literal["call", "put"] = call_put.lower()
        self._exercise_date: pd.Period = exercise_date
        self._exercise_ym: pd.Period = pd.Period(exercise_date, freq="M")
        self._price: float = price
        self._stock_price: float = stock_price
        self._strike_price: float = strike_price
        self._equity_index: EquityIndex = equity_index
        self._index_return_kind: Literal["total", "price"] = index_return_kind
        self._rf_curve: YieldCurve = risk_free_yield_curve
        self._cash_flow: float = 0.0
        self._payoff: float = 0.0
        self._purchase_amount: float = 0.0
        self._sale_proceeds: float = 0.0

        if volatility is None or math.isnan(volatility):
            volatility = BlackScholesCalculator.implied_volatility(
                call_put=call_put, price=price, s=stock_price, k=strike_price, r=self._r, q=q, tau=self.os_term_m / 12)
        else:
            calc_price = BlackScholesCalculator.price(
                call_put=call_put, s=stock_price, k=strike_price, r=self._r, q=q, sigma=volatility, tau=self.os_term_m / 12)
            if not math.isclose(self._price, calc_price, rel_tol=1e-6, abs_tol=1e-8):
                msg = f"Equity option {self.asset_id} price {price:.4f} != calculated {calc_price:.4f}."
                if GLOBAL_CHECK_MODE == CheckMode.RAISE:
                    raise ValueError(msg)
                warnings.warn(msg)
        self.volatility: float = volatility
        self.q: float = q

        # create array variables
        create_tdv = lambda name: make_proj_variable(name, model_engine=model_engine, owner=asset_id, tag='equity_option')
        self.tdv_qty_bd: TDimVariable = create_tdv("qty_bd")
        self.tdv_qty_ad: TDimVariable = create_tdv("qty_ad")
        self.tdv_cash_flow: TDimVariable = create_tdv("cash_flow")
        self.tdv_payoff: TDimVariable = create_tdv("payoff")
        self.tdv_stock_price: TDimVariable = create_tdv("stock_price")
        self.tdv_volatility: TDimVariable = create_tdv("volatility")
        self.tdv_q: TDimVariable = create_tdv("q")
        self.tdv_price: TDimVariable = create_tdv("price")
        self.tdv_market_value_bd: TDimVariable = create_tdv("market_value_bd")
        self.tdv_market_value_ad: TDimVariable = create_tdv("market_value_ad")
        self.tdv_purchase_amount: TDimVariable = create_tdv("purchase_amount")
        self.tdv_sale_proceeds: TDimVariable = create_tdv("sale_proceeds")

        t = self.time
        self.tdv_qty_ad[t] = self._qty
        self.tdv_stock_price[t] = self._stock_price
        self.tdv_volatility[t] = self.volatility
        self.tdv_q[t] = self.q
        self.tdv_price[t] = self._price
        self.tdv_market_value_ad[t] = self.market_value

    @property
    def qty(self) -> float:
        return self._qty

    @property
    def qty_prev(self) -> float:
        return self.tdv_qty_ad[self.time - 1]

    @property
    @transition(require_all=AssetPhase.ROLLED)
    def qty_bd(self) -> float:
        return self.tdv_qty_bd[self.time]

    @property
    def exercise_date(self) -> pd.Period:
        return self._exercise_date

    @property
    def os_term_m(self) -> int:
        return max((self._exercise_ym - self.period).n, 0)

    def is_alive(self, at: Literal["bop", "eop"], /) -> bool:
        maybe_raise_on_compare(at, must_in=("bop", "eop"))
        return (self.period < self._exercise_date) if at == "eop" else (self.period <= self._exercise_date)

    def _on_time_change(self) -> None:
        self._cash_flow = 0.0
        self._payoff = 0.0
        self._purchase_amount = 0.0
        self._sale_proceeds = 0.0

    @property
    def _r(self) -> float:
        return math.log(1 + self._rf_curve.spot[self.os_term_m])

    @transition(require_all=AssetPhase.ROLLED, require_offset=-1, mark=AssetPhase.ROLLED)
    def roll_forward(self, volatility: float | None = None, q: float | None = None, **kwargs) -> None:
        """
        Roll the equity option asset forward one period.

        Args:
            volatility (float | None): Annualized volatility; if None, the previous value is retained.
            q (float | None): Continuous annual dividend yield; if None, the previous value is retained.

        """
        t = self.time

        if not self.is_alive("bop"):
            self._qty = 0
            self._price = 0
            return

        self._stock_price *= 1 + (self._equity_index.price_return if self._index_return_kind == "price" else
                                  self._equity_index.total_return)

        if self.is_alive("eop"):
            self._payoff = 0.0
            if volatility is not None:
                self.volatility = volatility
            if q is not None:
                self.q = q
            self._price = BlackScholesCalculator.price(
                call_put=self._call_put, s=self._stock_price, k=self._strike_price,
                r=self._r, q=self.q, sigma=self.volatility, tau=self.os_term_m / 12)
        else:  # exercise at this month
            self._payoff = (max(self._stock_price - self._strike_price, 0.0) if self._call_put == "call" else
                            max(self._strike_price - self._stock_price, 0.0)) * self._qty
            self._price, self.volatility, self.q = 0.0, 0.0, 0.0

        self._cash_flow = self._payoff
        self.tdv_qty_bd[t] = self._qty
        self.tdv_qty_ad[t] = self._qty
        self.tdv_stock_price[t] = self._stock_price
        self.tdv_volatility[t] = self.volatility
        self.tdv_q[t] = self.q
        self.tdv_price[t] = self._price
        market_value = self._price * self._qty
        self.tdv_market_value_bd[t] = market_value
        self.tdv_market_value_ad[t] = market_value
        self.tdv_cash_flow[t] = self._cash_flow
        self.tdv_payoff[t] = self._payoff

    def get_greeks(self) -> Greeks:
        """
        Get greeks for the equity option.

        Returns:
            Greeks: Greeks object.
        """
        return BlackScholesCalculator.greeks(
            call_put=self._call_put, s=self._stock_price, k=self._strike_price,
            r=math.log(1 + self._rf_curve.spot[self.os_term_m]),
            q=self.q, sigma=self.volatility, tau=self.os_term_m / 12
        )

    @transition(require_all=AssetPhase.ROLLED)
    def buy_proportion(self, check_mode: CheckMode = GLOBAL_CHECK_MODE, *args, **kwargs) -> None:
        """
        Not allowed for equity option. Raises NotImplementedError.

        Args:
            check_mode (CheckMode): Check mode, defaults to `GLOBAL_CHECK_MODE`.

        Raises:
            NotImplementedError: Always.
        """
        check_mode.emit(f"{self._asset_id}: can not buy proportion.", errortype=NotImplementedError)

    @transition(require_all=AssetPhase.ROLLED)
    def sell_proportion(self, proportion: float, check_mode: CheckMode = GLOBAL_CHECK_MODE) -> None:
        """
        Sell a proportion of the equity option asset.

        Args:
            proportion (float): Proportion to sell.
            check_mode (CheckMode): Check mode, defaults to `GLOBAL_CHECK_MODE`.

        Raises:
            ValueError: If propn is negative.
        """
        if not self.is_alive("eop") or math.isclose(proportion, 0):
            return
        if proportion < 0:
            check_mode.emit(f"{self._asset_id}: can not sell negative proportion {proportion=:.4f}.")
            return
        if proportion > 1:
            check_mode.emit(f"{self._asset_id}: can not sell >100% proportion {proportion=:.4f}.")
            return
        qty = self._qty * proportion
        self._qty -= qty
        self._sale_proceeds += self._price * qty
        t = self.time
        self.tdv_qty_ad[t] = self._qty
        self.tdv_market_value_ad[t] = self.market_value
        self.tdv_sale_proceeds[t] = self._sale_proceeds

    def buy_profile(self, scale: float, check_mode: CheckMode = GLOBAL_CHECK_MODE) -> Self | None:
        """
        Scale the equity option profile by a factor, positive/negative scale represents long/short.

        Args:
            scale (float): Scaling factor.
            check_mode (CheckMode): Check mode, defaults to `GLOBAL_CHECK_MODE`.
        """
        if not self.is_alive("eop") or math.isclose(scale, 0):
            return None
        if scale < 0:
            check_mode.emit(f"'{self._asset_id}': can not buy negative scale {scale:.4f}.")
            return None
        self._qty *= scale
        self._purchase_amount = self._price * self._qty
        self.tdv_purchase_amount[self.time] = self._purchase_amount
        return self

    @property
    def price(self) -> float:
        return self._price

    @property
    def market_value(self) -> float:
        """float: Market value of the equity option asset."""
        return self._price * self._qty

    @property
    def market_value_prev(self) -> float:
        """float: Market value of the equity option asset for the previous period's closing value."""
        return self.tdv_market_value_ad[self.time - 1]

    @property
    @transition(require_all=AssetPhase.ROLLED)
    def market_value_bd(self) -> float:
        """float: Market value of the equity option asset before dealing."""
        return self.tdv_market_value_bd[self.time]

    @property
    @transition(require_all=AssetPhase.ROLLED)
    def cash_flow(self) -> float:
        """float: Current-period cash flow"""
        return self._cash_flow

    @property
    @transition(require_all=AssetPhase.ROLLED)
    def payoff(self) -> float:
        """float: Current-period option payoff"""
        return self._payoff

    @property
    def purchase_amount(self) -> float:
        """float: Cash paid to acquire equity options during the period."""
        return self._purchase_amount

    @property
    def sale_proceeds(self) -> float:
        """float: Cash received from disposing of equity options during the period."""
        return self._sale_proceeds

    def retrieve_cash_flow(self, t: int) -> float:
        maybe_raise_on_compare(t, must_ge=0, must_le=self.time)
        return self.tdv_cash_flow[t]

    def validate(self, mode: CheckMode = GLOBAL_CHECK_MODE, rel_tol: float = 1e-6, abs_tol: float = 1e-8) -> None:
        if mode == CheckMode.IGNORE or self.time == 0:
            return
        if not math.isclose(self.market_value_bd + self.purchase_amount - self.sale_proceeds, self.market_value,
                            rel_tol=rel_tol, abs_tol=abs_tol):
            mode.emit(
                f"time {self.time} - {self._asset_id} - FAILED: "
                f"'market_value_bd + purchase_amount - sale_proceeds == market_value'; "
                f"market_value_bd={self.market_value_bd:.4f}, purchase_amount={self.purchase_amount:.4f}, "
                f"sale_proceeds={self.sale_proceeds:.4f}, market_value={self.market_value:.4f}")
