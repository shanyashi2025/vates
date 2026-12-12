import pandas as pd
from collections.abc import Mapping
from typing import Literal

from vates._core import ProjModelEngine, TDimVariable, make_proj_variable
from vates.utils import transition, maybe_raise_on_compare
from vates.alm.econs import Currency
from vates.alm.assets.asset_base import BaseAsset, AssetPhase


class Cash(BaseAsset):
    """
    Represents a cash asset in the portfolio.

    Attributes:
        _nominal (float): Nominal value of the cash asset.

    """
    __slots__ = ('_nominal', '_cash_flow', '_interest', '_purchase_amount', '_sale_proceeds',
                 'tdv_market_value_bd', 'tdv_market_value_ad', 'tdv_purchase_amount', 'tdv_sale_proceeds',)

    def __init__(
        self,
        *,
        nominal: float,
        model_engine: ProjModelEngine | None = None,
        asset_id: str = "",
        currency: Currency | None = None,
        attr_aliases: Mapping[str, str] | None = None,
        entry_date: pd.Period | None = None,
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
        """
        super().__init__(model_engine=model_engine, asset_id=asset_id, is_profile=False,
                         entry_date=entry_date, currency=currency, attr_aliases=attr_aliases, **kwargs)
        self._nominal: float = self._ensure_non_zero(nominal)
        self._cash_flow: float = 0.0
        self._interest: float = 0.0
        self._purchase_amount: float = 0.0
        self._sale_proceeds: float = 0.0

        create_tdv = lambda name: make_proj_variable(name, model_engine=model_engine, owner=asset_id, tag='cash')
        self.tdv_market_value_bd: TDimVariable = create_tdv("market_value_bd")
        self.tdv_market_value_ad: TDimVariable = create_tdv("market_value_ad")
        self.tdv_cash_flow: TDimVariable = create_tdv("cash_flow")
        self.tdv_interest: TDimVariable = create_tdv("interest")
        self.tdv_purchase_amount: TDimVariable = create_tdv("purchase_amount")
        self.tdv_sale_proceeds: TDimVariable = create_tdv("sale_proceeds")

        self.tdv_market_value_ad[self.time] = self._nominal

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

    @transition(require_all=AssetPhase.FINALIZED, require_offset=-1, require_not=AssetPhase.ROLLED, mark=AssetPhase.ROLLED)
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

        self.tdv_market_value_bd[t] = self._nominal
        self.tdv_cash_flow[t] = self._cash_flow
        self.tdv_interest[t] = self._interest

    def adjust_nominal(self, amount: float) -> None:
        """
        Adjust the nominal of the cash asset.

        Args:
            amount (float): Amount to adjust.
        """
        self._nominal += amount
        self._nominal = self._ensure_non_zero(self._nominal)
        if amount > 0.0:
            self._purchase_amount += amount
        else:
            self._sale_proceeds += -amount

    @transition(require_all=AssetPhase.ROLLED, require_not=AssetPhase.FINALIZED)
    def buy_proportion(self, proportion: float) -> None:
        """
        Buy a proportion of the cash asset.

        Args:
            proportion (float): Proportion to buy.
        """
        self.adjust_nominal(self._nominal * proportion)

    @transition(require_all=AssetPhase.ROLLED, require_not=AssetPhase.FINALIZED)
    def sell_proportion(self, proportion: float) -> None:
        """
        Sell a proportion of the cash asset.

        Args:
            proportion (float): Proportion to sell.
        """
        self.adjust_nominal(self._nominal * -proportion)

    def buy_profile(self, *args, **kwargs):
        """
        Not allowed for cash. Raises NotImplementedError.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("Not applicable for 'Cash' instance.")

    @transition(require_all=AssetPhase.ROLLED, mark=AssetPhase.FINALIZED)
    def finalize_period(self, **kwargs) -> None:
        """
        Update the cash asset after dealing.
        """
        t = self.time
        self.tdv_market_value_ad[t] = self.market_value
        self.tdv_purchase_amount[t] = self._purchase_amount
        self.tdv_sale_proceeds[t] = self._sale_proceeds

    @property
    def market_value(self) -> float:
        """float: Market value of the cash asset."""
        return self._nominal

    @property
    def cash_flow(self) -> float:
        """float: Current-period cash flow"""
        return self._cash_flow

    @property
    def interest(self) -> float:
        """float: Current-period interest"""
        return self._interest

    @property
    def purchase_amount(self) -> float:
        """float: Cash paid to increase the cash asset during the period."""
        return self._purchase_amount

    @property
    def sale_proceeds(self) -> float:
        """float: Cash received from reducing the cash asset during the period."""
        return self._sale_proceeds

    def retrieve_cash_flow(self, t: int) -> float:
        maybe_raise_on_compare(t, must_ge=0, must_le=self.time)
        return self.tdv_cash_flow[t]
