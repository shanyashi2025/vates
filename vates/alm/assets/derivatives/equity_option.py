import math
import pandas as pd
import warnings
from collections.abc import Mapping
from typing import Literal, Self

from vates._core import ProjModelEngine, TDimVariable, make_proj_variable
from vates.global_conf import GLOBAL_CHECK_MODE, CheckMode
from vates.utils import transition, maybe_raise_on_compare
from vates.finmath import CallPut, BlackScholesCalculator
from vates.alm.econs import Currency, EquityIndex, YieldCurve
from vates.alm.assets.asset_base import BaseAsset, AssetPhase


class EquityOption(BaseAsset):
    """
    Represents an equity option asset.

    Attributes:
        _call_put (CallPut): Call or put option.
        _exercise_date (pd.Period): Option exercise date.
        _price (float): Option price (market value).
        _stock_price (float): Underlying stock price.
        _strike_price (float): Strike price.
        _equity_index (EquityIndex): Associated equity index.
        _index_return_kind (Literal["total", "price"]): Return series used to update the underlying stock price.
        _rf_curve (YieldCurve): Risk-free curve.
        _volatility (float): Annualized volatility of the underlying (standard deviation of log returns).
        _q (float): Dividend yield assumption (continuously compounded).
    """
    __slots__ = ('_qty', '_call_put', '_exercise_date', '_price', '_stock_price', '_strike_price', '_equity_index', '_n_clone',
                 '_index_return_kind', '_rf_curve', '_volatility', '_cash_flow', '_payoff', '_purchase_amount', '_sale_proceeds',
                 'tdv_qty_bd', 'tdv_qty_ad', 'tdv_cash_flow', 'tdv_payoff', 'tdv_stock_price', 'tdv_price',
                 'tdv_volatility', 'tdv_q',
                 'tdv_market_value_bd', 'tdv_market_value_ad', 'tdv_purchase_amount', 'tdv_sale_proceeds',)

    def __init__(
        self,
        *,
        call_put: CallPut | str,
        exercise_date: pd.Period,
        price: float,
        stock_price: float,
        strike_price: float,
        equity_index: EquityIndex,
        index_return_kind: Literal["total", "price"],
        risk_free_yield_curve: YieldCurve,
        volatility: float = float("nan"),
        q: float = 0.0,
        model_engine: ProjModelEngine | None = None,
        asset_id: str = "",
        is_profile: bool = False,
        qty: float = 1.0,
        currency: Currency | None = None,
        attr_aliases: Mapping[str, str] | None = None,
        entry_date: pd.Period | None = None,
        require_validation: bool = GLOBAL_CHECK_MODE != CheckMode.BYPASS,
        **kwargs
    ):
        """
        Initialize an EquityOption asset.

        Args:
            asset_id (str): Asset identifier.
            is_profile (bool): Ture if profile asset, False if existing asset.
            qty (float): Number of units, +ve/-ve represents long/short position.
            currency (Currency): Asset currency.
            call_put (CallPut): Call or put option.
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
        super().__init__(model_engine=model_engine, asset_id=asset_id, is_profile=is_profile,
                         entry_date=entry_date, currency=currency, attr_aliases=attr_aliases, **kwargs)
        self._qty: float = qty
        self._call_put: CallPut = CallPut[call_put.upper()] if isinstance(call_put, str) else call_put
        self._exercise_date: pd.Period = exercise_date
        self._price: float = price
        self._stock_price: float = stock_price
        self._strike_price: float = strike_price
        self._equity_index: EquityIndex = equity_index
        self._index_return_kind: Literal["total", "price"] = index_return_kind
        self._rf_curve: YieldCurve = risk_free_yield_curve
        self._volatility: float = volatility
        self._q: float = q
        self._cash_flow: float = 0.0
        self._payoff: float = 0.0
        self._purchase_amount: float = 0.0
        self._sale_proceeds: float = 0.0
        self._n_clone: int = 0

        if require_validation:
            calc_price = BlackScholesCalculator.price(
                call_put=self._call_put, s=self._stock_price, k=self._strike_price,
                r=math.log(1 + self._rf_curve.spot_rates[self.os_term_m]),
                q=self._q, sigma=self._volatility, tau=self.os_term_m / 12)
            if not math.isclose(self._price, calc_price, rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(f"Equity option {self.asset_id} price {price:.4f} != calculated {calc_price:.4f}.")

        # create array variables
        create_tdv = lambda name: make_proj_variable(name, model_engine=model_engine, owner=asset_id, group='equity_option')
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
        self.tdv_volatility[t] = self._volatility
        self.tdv_q[t] = self._q
        self.tdv_price[t] = self._price
        self.tdv_market_value_ad[t] = self.market_value

    @property
    def qty(self) -> float:
        return self._qty

    @property
    def volatility(self) -> float:
        """Annualized volatility of the underlying."""
        return self._volatility

    @volatility.setter
    def volatility(self, value: float) -> None:
        self._volatility = value

    @property
    def q(self) -> float:
        """Continuous annual dividend yield"""
        return self._q

    @q.setter
    def q(self, value: float) -> None:
        self._q = value

    @property
    def os_term_m(self) -> int:
        return max((self._exercise_date - self.period).n, 0)

    def is_alive(self, at: Literal["bop", "eop"], /) -> bool:
        maybe_raise_on_compare(at, must_in=("bop", "eop"))
        return (self.period < self._exercise_date) if at == "eop" else (self.period <= self._exercise_date)

    def _on_time_change(self) -> None:
        self._cash_flow = 0.0
        self._payoff = 0.0
        self._purchase_amount = 0.0
        self._sale_proceeds = 0.0

    @transition(require_all=AssetPhase.FINALIZED, require_offset=-1, require_not=AssetPhase.ROLLED, mark=AssetPhase.ROLLED)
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
                self._volatility = volatility
            if q is not None:
                self._q = q
            self._price = BlackScholesCalculator.price(
                call_put=self._call_put, s=self._stock_price, k=self._strike_price,
                r=math.log(1 + self._rf_curve.spot_rates[self.os_term_m]),
                q=self._q, sigma=self._volatility, tau=self.os_term_m / 12)
        else:  # exercise at this month
            self._payoff = (max(self._stock_price - self._strike_price, 0.0) if self._call_put == CallPut.CALL else
                            max(self._strike_price - self._stock_price, 0.0)) * self._qty
            self._price, self._volatility, self._q = 0.0, 0.0, 0.0

        self._cash_flow = self._payoff
        self.tdv_qty_bd[t] = self._qty
        self.tdv_stock_price[t] = self._stock_price
        self.tdv_volatility[t] = self._volatility
        self.tdv_q[t] = self._q
        self.tdv_price[t] = self._price
        self.tdv_market_value_bd[t] = self._price * self._qty
        self.tdv_cash_flow[t] = self._cash_flow
        self.tdv_payoff[t] = self._payoff

    def get_greeks(self) -> dict[str, float]:
        """
        Get greeks for the equity option.

        Returns:
            dict[str, float]: dictionary of greeks.
        """
        return BlackScholesCalculator.greeks(
            call_put=self._call_put, s=self._stock_price, k=self._strike_price,
            r=math.log(1 + self._rf_curve.spot_rates[self.os_term_m]),
            q=self._q, sigma=self._volatility, tau=self.os_term_m / 12
        )

    @transition(require_all=AssetPhase.ROLLED, require_not=AssetPhase.FINALIZED)
    def buy_proportion(self, *args, **kwargs) -> None:
        """
        Not allowed for equity option. Raises NotImplementedError.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("Can not buy equity option by scaling existing instance.")

    @transition(require_all=AssetPhase.ROLLED, require_not=AssetPhase.FINALIZED)
    def sell_proportion(self, proportion: float) -> None:
        """
        Sell a proportion of the equity option asset.

        Args:
            proportion (float): Proportion to sell.

        Raises:
            ValueError: If propn is negative.
        """
        if not self.is_alive("eop"):
            return
        if not (0 < proportion <= 1):
            warnings.warn(f"Buying proportion {proportion:.4f} of an existing equity option '{self._asset_id}', "
                          f"normally expected: 0 < proportion <=1.")
        qty = self._qty * proportion
        self._qty -= qty
        self._sale_proceeds += self._price * qty

    @transition(require_all=AssetPhase.PROFILE)
    def buy_profile(self, scale: float, *, new_asset_id: str | None = None) -> Self | None:
        """
        Scale the equity option profile by a factor, positive/negative scale represents long/short.

        Args:
            scale (float): Scaling factor.
            new_asset_id (str): Asset id for new asset.
        """
        if not self.is_alive("eop"):
            return None
        if not self._is_profile:
            raise ValueError("This equity option object is not a profile.")

        if new_asset_id is None:
            new_asset_id = self.asset_id + ("" if self._n_clone == 0 else f"_{self._n_clone}")

        qty = self._qty * scale

        clone = self.__class__(
            qty=qty,
            call_put=self._call_put,
            exercise_date=self._exercise_date,
            price=self._price,
            stock_price=self._stock_price,
            strike_price=self._strike_price,
            equity_index=self._equity_index,
            index_return_kind=self._index_return_kind,
            risk_free_yield_curve=self._rf_curve,
            volatility=self._volatility,
            model_engine=self._model_ref(),
            asset_id=new_asset_id,
            is_profile=False,
            currency=self._currency,
            attr_aliases=self._attr_aliases,
            entry_date=self.period,
        )
        self._copy_dynamic_attrs_to(clone)
        clone._purchase_amount = clone._price * qty
        self._n_clone += 1
        return clone

    @transition(require_all=AssetPhase.ROLLED, mark=AssetPhase.FINALIZED)
    def finalize_period(self, **kwargs) -> None:
        """
        Update the equity option asset after dealing.
        """
        t = self.time
        self.tdv_qty_ad[t] = self._qty
        self.tdv_market_value_ad[t] = self.market_value
        self.tdv_purchase_amount[t] = self._purchase_amount
        self.tdv_sale_proceeds[t] = self._sale_proceeds

    @property
    def price(self) -> float:
        return self._price

    @property
    def market_value(self) -> float:
        """float: Market value of the equity option asset."""
        return self._price * self._qty

    @property
    @transition(require_all=AssetPhase.ROLLED)
    def cash_flow(self) -> float:
        """float: Cash flow in period"""
        return self._cash_flow

    @property
    @transition(require_all=AssetPhase.ROLLED)
    def payoff(self) -> float:
        """float: Option payoff in period"""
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
