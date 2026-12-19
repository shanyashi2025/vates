import math
import pandas as pd
from collections.abc import Mapping
from typing import Literal, Self

from vates._core import ProjModelEngine, TDimVariable, make_proj_variable
from vates.global_conf import GLOBAL_CHECK_MODE, CheckMode
from vates.utils import time_guard
from vates.alm.econs import Currency, EquityIndex
from vates.alm.assets.asset_base import BaseAsset


class EquityTrajectory:
    __slots__ = ('cash_flow', 'dividend', 'purchase_amount', 'sale_proceeds', 'market_value_bd', 'market_value_ad',
                 'historical_cost_bd', 'historical_cost_ad',)
    _FIELDS = frozenset({'cash_flow', 'dividend', 'purchase_amount', 'sale_proceeds', 'market_value_bd',
                         'market_value_ad', 'historical_cost_bd', 'historical_cost_ad',})

    def __init__(self, *, model_engine: ProjModelEngine | None, owner: str, tag: str, names: Mapping[str, str] | None):
        names = dict(names or {})
        resolved_names = {field: names.get(field, field) for field in self._FIELDS}
        def _make(field: str) -> TDimVariable:
            return make_proj_variable(resolved_names[field], model_engine=model_engine, owner=owner, tag=tag)
        self.cash_flow: TDimVariable = _make("cash_flow")
        self.dividend: TDimVariable = _make("dividend")
        self.market_value_bd: TDimVariable = _make("market_value_bd")
        self.market_value_ad: TDimVariable = _make("market_value_ad")
        self.historical_cost_bd: TDimVariable = _make("historical_cost_bd")
        self.historical_cost_ad: TDimVariable = _make("historical_cost_ad")
        self.purchase_amount: TDimVariable = _make("purchase_amount")
        self.sale_proceeds: TDimVariable = _make("sale_proceeds")


class Equity(BaseAsset):
    """
    Represents an equity asset in the portfolio.

    Attributes:
        _equity_index (EquityIndex): Associated equity index.
        _market_value (float): Market value of the equity asset.
        _historical_cost (float): Cost basis of the equity asset.

    """
    __slots__ = ('_equity_index', '_market_value', '_historical_cost', '_cash_flow', '_dividend',
                 '_purchase_amount', '_sale_proceeds', '_trajectory', '_logger',)

    def __init__(
        self,
        *,
        market_value: float,
        equity_index: EquityIndex,
        historical_cost: float | None = None,
        attr_aliases: Mapping[str, str] | None = None,
        model_engine: ProjModelEngine | None = None,
        asset_id: str = "",
        currency: Currency | None = None,
        entry_date: pd.Period | None = None,
        output_variable_tag: str = "equity",
        output_variable_name_overrides: Mapping[str, str] | None = None,
        **kwargs
    ):
        """
        Initialize an Equity asset.

        Args:
            asset_id (str): Asset identifier.
            currency (Currency): Asset currency.
            market_value (float): Market value.
            historical_cost (float | None): Historical cost.
            equity_index (EquityIndex): Associated equity index.
            attr_aliases (Mapping[str, str]): Mapping of alias to named attribute.
            entry_date (pd.Period | None): Entry date; defaults to the period at initialization.
            output_variable_tag (str): Tag applied to equity variables in projection output.
            output_variable_name_overrides (Mapping[str, str] | None): Maps trajectory fields to output names.
        """
        super().__init__(model_engine=model_engine, asset_id=asset_id, entry_date=entry_date, currency=currency,
                         attr_aliases=attr_aliases, **kwargs)
        self._equity_index: EquityIndex = equity_index
        self._market_value: float = self._nonzero(market_value)
        self._historical_cost: float = self._market_value if (historical_cost is None) else self._nonzero(historical_cost)
        self._dividend: float = 0.0
        self._cash_flow: float = 0.0
        self._purchase_amount: float = 0.0
        self._sale_proceeds: float = 0.0
        self._logger = model_engine.logger if model_engine else None
        self._trajectory: EquityTrajectory = EquityTrajectory(
            model_engine=model_engine, owner=asset_id, tag=output_variable_tag, names=output_variable_name_overrides)

        t = self.time
        traj = self._trajectory
        traj.market_value_ad[t] = self._market_value
        traj.historical_cost_ad[t] = self._historical_cost

    def is_alive(self, at: Literal["bop", "eop"], /) -> bool:
        return True

    def _on_time_change(self) -> None:
        self._dividend = 0.0
        self._cash_flow = 0.0
        self._purchase_amount = 0.0
        self._sale_proceeds = 0.0

    @time_guard("_time_marker", require_offset=-1, mark=True)
    def roll_forward(self, **kwargs) -> None:
        """
        Roll the equity asset forward one period, updating value and dividend.
        """
        self._dividend = self._market_value * self._equity_index.dividend_yield
        self._cash_flow = self._dividend
        self._market_value = self._market_value * (1 + self._equity_index.price_return)

        t = self.time
        traj = self._trajectory
        traj.dividend[t] = self._dividend
        traj.cash_flow[t] = self._cash_flow
        traj.market_value_bd[t] = self._market_value
        traj.market_value_ad[t] = self._market_value
        traj.historical_cost_bd[t] = self._historical_cost
        traj.historical_cost_ad[t] = self._historical_cost

    @time_guard("_time_marker", require_offset=0)
    def buy_proportion(self, proportion: float, check_mode: CheckMode = GLOBAL_CHECK_MODE) -> None:
        """
        Buy a proportion of the equity asset.

        Args:
            proportion (float): Proportion to buy.
            check_mode (CheckMode): Check mode, defaults to `GLOBAL_CHECK_MODE`.
        """
        if math.isclose(proportion, 0):
            return
        if proportion < 0:
            check_mode.emit(f"'{self._asset_id}': can not buy negative proportion: {proportion:.4f}.",
                            logger=self._logger)
            return
        amount = self._market_value * proportion
        self._purchase_amount += amount
        self._market_value = self._nonzero(self._market_value + amount)
        self._historical_cost = self._nonzero(self._historical_cost + amount)
        traj = self._trajectory
        t = self.time
        traj.market_value_ad[t] = self._market_value
        traj.historical_cost_ad[t] = self._historical_cost
        traj.purchase_amount[t] = self._purchase_amount

    @time_guard("_time_marker", require_offset=0)
    def sell_proportion(self, proportion: float, check_mode: CheckMode = GLOBAL_CHECK_MODE) -> None:
        """
        Sell a proportion of the equity asset. Historical cost is calculated on Pro Rata basis.

        Args:
            proportion (float): Proportion to sell.
            check_mode (CheckMode): Check mode, defaults to `GLOBAL_CHECK_MODE`.
        """
        if math.isclose(proportion, 0):
            return
        if proportion < 0:
            check_mode.emit(f"{self._asset_id}: can not sell negative proportion {proportion=:.4f}.", logger=self._logger)
            return
        if proportion > 1:
            check_mode.emit(f"{self._asset_id}: can not sell >100% proportion {proportion=:.4f}.", logger=self._logger)
            return
        amount = self._market_value * proportion
        self._sale_proceeds += amount
        self._market_value = self._nonzero(self._market_value - amount)
        self._historical_cost = self._nonzero(self._historical_cost * (1 - proportion))
        t = self.time
        traj = self._trajectory
        traj.market_value_ad[t] = self._market_value
        traj.historical_cost_ad[t] = self._historical_cost
        traj.sale_proceeds[t] = self._sale_proceeds

    @property
    def purchase_amount(self) -> float:
        return self._purchase_amount

    @property
    def sale_proceeds(self) -> float:
        return self._sale_proceeds

    def buy_profile(self, scale: float, check_mode: CheckMode = GLOBAL_CHECK_MODE) -> Self | None:
        """
        Scale the equity profile by a factor.

        Args:
            scale (float): Scaling factor.
            check_mode (CheckMode): Check mode, defaults to `GLOBAL_CHECK_MODE`.
        """
        if math.isclose(scale, 0):
            return None
        if scale < 0:
            check_mode.emit(f"'{self._asset_id}': can not buy negative scale {scale:.4f}.", logger=self._logger)
            return None
        if not math.isclose(self._market_value, self._historical_cost, rel_tol=1e-6, abs_tol=1e-8):
            check_mode.emit(f"'{self._asset_id}': can not buy profile, market value {self._market_value:.4f}"
                            f" != historical cost {self._historical_cost:.4f}.", logger=self._logger)
            return None
        amount = self._nonzero(self._market_value * scale)
        self._market_value = amount
        self._historical_cost = amount
        self._purchase_amount = amount
        t = self.time
        traj = self._trajectory
        traj.market_value_ad[t] = self._market_value
        traj.historical_cost_ad[t] = self._historical_cost
        traj.purchase_amount[t] = self._purchase_amount
        return self

    @property
    def market_value(self) -> float:
        """float: Market value of the equity asset."""
        return self._market_value

    @property
    def market_value_prev(self) -> float:
        """float: Market value of the equity asset for the previous period's closing value."""
        return self._trajectory.market_value_ad[self.time - 1] if self.time > 0 else float("nan")

    @property
    @time_guard("_time_marker", require_offset=0)
    def market_value_bd(self) -> float:
        """float: Market value of the equity asset before dealing."""
        return self._trajectory.market_value_bd[self.time] if self.time >= 1 else float("nan")

    @property
    def historical_cost(self) -> float:
        """float: Historical cost of the equity asset."""
        return self._historical_cost

    @property
    def historical_cost_prev(self) -> float:
        """float: Historical cost of the equity asset for the previous period's closing value."""
        return self._trajectory.historical_cost_ad[self.time - 1] if self.time > 0 else float("nan")

    @property
    @time_guard("_time_marker", require_offset=0)
    def historical_cost_bd(self) -> float:
        """float: Historical cost of the equity asset before dealing."""
        return self._trajectory.historical_cost_bd[self.time]

    @property
    @time_guard("_time_marker", require_offset=0)
    def cash_flow(self) -> float:
        """float: Cash flow in period"""
        return self._cash_flow

    @property
    @time_guard("_time_marker", require_offset=0)
    def dividend(self) -> float:
        """float: Dividend in period"""
        return self._dividend

    @property
    def trajectory(self) -> EquityTrajectory:
        """EquityTrajectory: Trajectory of the equity asset."""
        return self._trajectory

    def validate(self, mode: CheckMode = GLOBAL_CHECK_MODE, rel_tol: float = 1e-6, abs_tol: float = 1e-8) -> None:
        if mode is CheckMode.IGNORE or self.time == 0:
            return
        if not math.isclose(self.cash_flow, self.dividend, rel_tol=rel_tol, abs_tol=abs_tol):
            mode.emit(
                f"time {self.time} - {self._asset_id} - FAILED: 'cash_flow == dividend'; "
                f"cash_flow={self.cash_flow:.4f}, dividend={self.dividend:.4f}", logger=self._logger)
        if not math.isclose(self.market_value_bd + self.purchase_amount - self.sale_proceeds, self.market_value,
                            rel_tol=rel_tol, abs_tol=abs_tol):
            mode.emit(
                f"time {self.time} - {self._asset_id} - FAILED: "
                f"'market_value_bd + purchase_amount - sale_proceeds == market_value'; "
                f"market_value_bd={self.market_value_bd:.4f}, purchase_amount={self.purchase_amount:.4f}, "
                f"sale_proceeds={self.sale_proceeds:.4f}, market_value={self.market_value:.4f}", logger=self._logger)
        if not math.isclose(self.historical_cost_bd, self.historical_cost_prev, rel_tol=rel_tol, abs_tol=abs_tol):
            mode.emit(
                f"time {self.time} - {self._asset_id} - FAILED: 'historical_cost_bd == historical_cost_prev'; "
                f"historical_cost_bd={self.historical_cost_bd:.4f}, historical_cost_prev={self.historical_cost_prev:.4f}",
                logger=self._logger)
        if math.isclose(self.purchase_amount, 0) and math.isclose(self.sale_proceeds, 0):
            if not math.isclose(self.historical_cost_bd, self.historical_cost, rel_tol=rel_tol, abs_tol=abs_tol):
                mode.emit(
                    f"time {self.time} - {self._asset_id} - FAILED: 'historical_cost == historical_cost'; "
                    f"historical_cost_bd={self.historical_cost_bd:.4f}, historical_cost={self.historical_cost:.4f}",
                    logger=self._logger)
        elif math.isclose(self.sale_proceeds, 0):
            if not math.isclose(self.historical_cost_bd + self.purchase_amount, self.historical_cost,
                                rel_tol=rel_tol, abs_tol=abs_tol):
                mode.emit(
                    f"time {self.time} - {self._asset_id} - FAILED: "
                    f"'historical_cost_bd + purchase_amount == historical_cost'; "
                    f"historical_cost_bd={self.historical_cost_bd:.4f}, purchase_amount={self.purchase_amount:.4f}, "
                    f"historical_cost={self.historical_cost:.4f}", logger=self._logger)
        elif math.isclose(self.purchase_amount, 0):
            if not math.isclose(self.historical_cost_bd * self.market_value / self.market_value_bd, self.historical_cost,
                                rel_tol=rel_tol, abs_tol=abs_tol):
                mode.emit(
                    f"time {self.time} - {self._asset_id} - FAILED: "
                    f"'historical_cost_bd * market_value / market_value_bd == historical_cost'; "
                    f"historical_cost_bd={self.historical_cost_bd:.4f}, market_value={self.market_value:.4f}, "
                    f"market_value_bd={self.market_value_bd}, historical_cost={self.historical_cost:.4f}",
                    logger=self._logger)
