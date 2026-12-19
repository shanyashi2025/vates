import math
import pandas as pd
from collections.abc import Mapping
from typing import Literal

from vates._core import ProjModelEngine, TDimVariable, make_proj_variable
from vates.global_conf import GLOBAL_CHECK_MODE, CheckMode
from vates.utils import time_guard
from vates.alm.econs import Currency
from vates.alm.assets.asset_base import BaseAsset


class CashTrajectory:
    __slots__ = ('market_value_bd', 'market_value_ad', 'cash_flow', 'interest', 'purchase_amount', 'sale_proceeds',)
    _FIELDS = frozenset({
        'market_value_bd', 'market_value_ad', 'cash_flow', 'interest','purchase_amount', 'sale_proceeds',})

    def __init__(self, *, model_engine: ProjModelEngine | None, owner: str, tag: str, names: Mapping[str, str] | None):
        names = dict(names or {})
        resolved_names = {field: names.get(field, field) for field in self._FIELDS}
        def _make(field: str) -> TDimVariable:
            return make_proj_variable(resolved_names[field], model_engine=model_engine, owner=owner, tag=tag)
        self.market_value_bd: TDimVariable = _make("market_value_bd")
        self.market_value_ad: TDimVariable = _make("market_value_ad")
        self.purchase_amount: TDimVariable = _make("purchase_amount")
        self.cash_flow: TDimVariable = _make("cash_flow")
        self.interest: TDimVariable = _make("interest")
        self.sale_proceeds: TDimVariable = _make("sale_proceeds")


class Cash(BaseAsset):
    """
    Represents a cash asset in the portfolio.

    Attributes:
        _nominal (float): Nominal value of the cash asset.

    """
    __slots__ = ('_nominal', '_cash_flow', '_interest', '_purchase_amount', '_sale_proceeds', '_trajectory', '_logger',)

    def __init__(
        self,
        *,
        nominal: float,
        model_engine: ProjModelEngine | None = None,
        asset_id: str = "",
        currency: Currency | None = None,
        attr_aliases: Mapping[str, str] | None = None,
        entry_date: pd.Period | None = None,
        output_variable_tag: str = "cash",
        output_variable_name_overrides: Mapping[str, str] | None = None,
        **kwargs
    ):
        """
        Initialize a Cash asset.

        Args:
            asset_id (str): Asset identifier.
            currency (Currency): Asset currency.
            nominal (float): Nominal value.
            attr_aliases (Mapping[str, str]): Mapping of alias to named attribute.
            entry_date (pd.Period | None): Entry date; defaults to the period at initialization.
            output_variable_tag (str): Tag applied to cash variables in projection output.
            output_variable_name_overrides (Mapping[str, str] | None): Maps trajectory fields to output names.
        """
        super().__init__(model_engine=model_engine, asset_id=asset_id, entry_date=entry_date, currency=currency,
                         attr_aliases=attr_aliases, **kwargs)
        self._nominal: float = self._nonzero(nominal)
        self._cash_flow: float = 0.0
        self._interest: float = 0.0
        self._purchase_amount: float = 0.0
        self._sale_proceeds: float = 0.0
        self._logger = model_engine.logger if model_engine else None
        self._trajectory: CashTrajectory = CashTrajectory(model_engine=model_engine, owner=asset_id,
                                                          tag=output_variable_tag, names=output_variable_name_overrides)
        self._trajectory.market_value_ad[self.time] = self._nominal

    def is_alive(self, at: Literal["bop", "eop"], /) -> bool:
        return True

    @property
    def nominal(self) -> float:
        return self._nominal

    def _on_time_change(self) -> None:
        self._cash_flow = 0.0
        self._interest = 0.0
        self._purchase_amount = 0.0
        self._sale_proceeds = 0.0

    @time_guard("_time_marker", require_offset=-1, mark=True)
    def roll_forward(self, *, interest_rate: float, interest_treatment: Literal["cash_flow", "capitalized"] = "capitalized",
                     **kwargs) -> None:
        """
        Roll the cash asset forward one period.

        Args:
            interest_rate (float): Periodic interest rate. For example, 0.01 represents 1%.
            interest_treatment (Literal["cash_flow", "capitalized"]): Treatment of interest,
                - "cash_flow": interest is recorded as period cash flow;
                - "capitalized": interest increases the nominal balance.

        """
        t = self.time
        self._interest = self._nominal * interest_rate
        if interest_treatment == "cash_flow":
            self._cash_flow = self._interest
        else:
            self._nominal += self._interest
        traj = self._trajectory
        traj.market_value_bd[t] = self._nominal
        traj.market_value_ad[t] = self._nominal
        traj.cash_flow[t] = self._cash_flow
        traj.interest[t] = self._interest

    def adjust_nominal(self, amount: float) -> None:
        """
        Adjust the nominal of the cash asset.

        Args:
            amount (float): Amount to adjust.
        """
        t = self.time
        self._nominal = self._nonzero(self._nominal + amount)
        traj = self._trajectory
        traj.market_value_ad[t] = self.market_value
        if amount > 0.0:
            self._purchase_amount += amount
            traj.purchase_amount[t] = self._purchase_amount
        else:
            self._sale_proceeds -= amount
            traj.sale_proceeds[t] = self._sale_proceeds

    @time_guard("_time_marker", require_offset=0)
    def buy_proportion(self, proportion: float) -> None:
        """
        Buy a proportion of the cash asset.

        Args:
            proportion (float): Proportion to buy.
        """
        self.adjust_nominal(self._nominal * proportion)

    @time_guard("_time_marker", require_offset=0)
    def sell_proportion(self, proportion: float) -> None:
        """
        Sell a proportion of the cash asset.

        Args:
            proportion (float): Proportion to sell.
        """
        self.adjust_nominal(self._nominal * -proportion)

    def buy_profile(self, check_mode: CheckMode = GLOBAL_CHECK_MODE, *args, **kwargs) -> None:
        """
        Not allowed for cash. Raises NotImplementedError.

        Args:
            check_mode (CheckMode): Check mode, defaults to `GLOBAL_CHECK_MODE`.

        Raises:
            NotImplementedError: Always.
        """
        check_mode.emit("Not applicable for 'Cash' instance.", errortype=NotImplementedError,
                        logger=self._logger)

    @property
    def market_value(self) -> float:
        """float: Market value of the cash asset."""
        return self._nominal

    @property
    def market_value_prev(self) -> float:
        """float: Market value of the cash asset for the previous period's closing value."""
        return self._trajectory.market_value_ad[self.time - 1] if self.time > 0 else float("nan")

    @property
    @time_guard("_time_marker", require_offset=0)
    def market_value_bd(self) -> float:
        """float: Market value of the cash asset before dealing."""
        return self._trajectory.market_value_bd[self.time]

    @property
    @time_guard("_time_marker", require_offset=0)
    def cash_flow(self) -> float:
        """float: Current-period cash flow"""
        return self._cash_flow

    @property
    @time_guard("_time_marker", require_offset=0)
    def interest(self) -> float:
        """float: Current-period interest"""
        return self._interest

    @property
    def purchase_amount(self) -> float:
        """float: Cash paid to increase the `Cash` asset during the period."""
        return self._purchase_amount

    @property
    def sale_proceeds(self) -> float:
        """float: Cash received from reducing the `Cash` asset during the period."""
        return self._sale_proceeds

    @property
    def trajectory(self) -> CashTrajectory:
        """CashTrajectory: Trajectory of the cash asset."""
        return self._trajectory

    def validate(self, mode: CheckMode = GLOBAL_CHECK_MODE, rel_tol: float = 1e-6, abs_tol: float = 1e-8) -> None:
        if mode is CheckMode.IGNORE or self.time == 0:
            return
        if not math.isclose(self.market_value_prev + self.interest - self.cash_flow, self.market_value_bd,
                            rel_tol=rel_tol, abs_tol=abs_tol):
            mode.emit(
                f"time {self.time} - {self._asset_id} - FAILED: "
                f"'market_value_prev + interest - cash_flow == market_value_bd'; "
                f"interest={self.interest:.4f}, cash_flow={self.cash_flow:.4f}, "
                f"market_value_bd={self.market_value_bd:.4f}", logger=self._logger)
        if not math.isclose(self.market_value_bd + self.purchase_amount - self.sale_proceeds, self.market_value,
                            rel_tol=rel_tol, abs_tol=abs_tol):
            mode.emit(
                f"time {self.time} - {self._asset_id} - FAILED: "
                f"'market_value_bd + purchase_amount - sale_proceeds == market_value'; "
                f"market_value_bd={self.market_value_bd:.4f}, purchase_amount={self.purchase_amount:.4f}, "
                f"sale_proceeds={self.sale_proceeds:.4f}, market_value={self.market_value:.4f}", logger=self._logger)