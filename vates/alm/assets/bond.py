import math
import pandas as pd
from collections.abc import Mapping
from typing import Literal, Self

from vates._core import ProjModelEngine, TDimVariable, make_proj_variable
from vates.global_conf import GLOBAL_CHECK_MODE, CheckMode
from vates.utils import time_guard
from vates.alm.econs import Currency, YieldCurve, DefaultRisk, DefaultRiskParams
from vates.alm.assets.asset_base import BaseAsset
from vates.alm.assets._bond_component import (BondParameters, BondCashFlow, BondCashFlowGenerator, BondAmortizer,
                                              BondPricer, BondRiskMetrics)


class BondTrajectory:
    __slots__ = ('qty_default', 'qty_maturity', 'qty_bd', 'qty_ad', 'cash_flow', 'extra_spread', 'coupon', 'principal',
                 'recovery', 'credit_loss', 'interest', 'market_price', 'amortized_price', 'market_value_bd',
                 'market_value_ad', 'amortized_cost_bd', 'amortized_cost_ad', 'purchase_amount', 'sale_proceeds',
                 'accrued_interest_bd', 'accrued_interest_ad',)

    _FIELDS = frozenset({
        'qty_default', 'qty_maturity', 'qty_bd', 'qty_ad', 'cash_flow', 'extra_spread', 'coupon', 'principal',
        'recovery', 'credit_loss', 'interest', 'market_price', 'amortized_price', 'market_value_bd', 'market_value_ad',
        'amortized_cost_bd', 'amortized_cost_ad', 'purchase_amount', 'sale_proceeds',
        'accrued_interest_bd', 'accrued_interest_ad',
    })

    def __init__(self, *, model_engine: ProjModelEngine | None, owner: str, tag: str, names: Mapping[str, str] | None):
        names = dict(names or {})
        resolved_names = {field: names.get(field, field) for field in self._FIELDS}
        def _make(field: str) -> TDimVariable:
            return make_proj_variable(resolved_names[field], model_engine=model_engine, owner=owner, tag=tag)
        self.qty_default: TDimVariable = _make("qty_default")
        self.qty_maturity: TDimVariable = _make("qty_maturity")
        self.qty_bd: TDimVariable = _make("qty_bd")
        self.qty_ad: TDimVariable = _make("qty_ad")
        self.cash_flow: TDimVariable = _make("cash_flow")
        self.coupon: TDimVariable = _make("coupon")
        self.principal: TDimVariable = _make("principal")
        self.recovery: TDimVariable = _make("recovery")
        self.credit_loss: TDimVariable = _make("credit_loss")
        self.interest: TDimVariable = _make("interest")
        self.extra_spread: TDimVariable = _make("extra_spread")
        self.market_price: TDimVariable = _make("market_price")
        self.amortized_price: TDimVariable = _make("amortized_price")
        self.market_value_bd: TDimVariable = _make("market_value_bd")
        self.amortized_cost_bd: TDimVariable = _make("amortized_cost_bd")
        self.market_value_ad: TDimVariable = _make("market_value_ad")
        self.amortized_cost_ad: TDimVariable = _make("amortized_cost_ad")
        self.purchase_amount: TDimVariable = _make("purchase_amount")
        self.sale_proceeds: TDimVariable = _make("sale_proceeds")
        self.accrued_interest_bd: TDimVariable = _make("accrued_interest_bd")
        self.accrued_interest_ad: TDimVariable = _make("accrued_interest_ad")


class Bond(BaseAsset):
    """
    Represents a bond asset in the portfolio.

    Attributes:
        _params (BondParameters): Bond parameters.
        _market_price (float): Market value price (dirty).
        extra_spread (float): Extra (or residual) spread applied on top of the yield curve.
        _amortized_price (float): Amortized price (dirty).
        _yield_curve (YieldCurve): Yield curve.
        _default_risk (DefaultRisk | DefaultRiskParams | None): Default risk.
        _cash_flow_gen (BondCashFlowGenerator): Cash flow generator.
        _amortizer (BondAmortizer): Bond amortization calculator.
        _pricer (BondPricer): Bond pricer.
    """
    __slots__ = ('_qty', '_params', '_market_price', '_amortized_price', '_yield_curve', 'extra_spread', '_aci',
                 '_default_risk', '_cash_flow', '_coupon', '_principal', '_recovery', '_credit_loss', '_interest',
                 '_purchase_amount', '_sale_proceeds', '_cash_flow_gen', '_amortizer', '_pricer', '_trajectory',
                 '_logger',)

    
    def __init__(
        self,
        *,
        issue_date: pd.Period,
        maturity_date: pd.Period,
        coupon_rate: float,
        coupon_frequency: int,
        face_value: float,
        issue_price: float = float("nan"),
        market_price: float,
        amortized_price: float,
        yield_curve: YieldCurve,
        extra_spread: float | None = None,
        attr_aliases: Mapping[str, str] | None = None,
        model_engine: ProjModelEngine | None = None,
        asset_id: str = "",
        qty: float = 1.0,
        currency: Currency | None = None,
        bond_cash_flow: BondCashFlow | None = None,
        default_risk: DefaultRisk | DefaultRiskParams | None = None,
        entry_date: pd.Period | None = None,
        output_variable_tag: str = "bond",
        output_variable_name_overrides: Mapping[str, str] | None = None,
        check_mode: CheckMode = GLOBAL_CHECK_MODE,
        **kwargs
    ):
        """
        Initialize a Bond asset.

        Args:
            asset_id (str): Asset identifier.
            qty (float): Number of units.
            currency (Currency): Asset currency.
            attr_aliases (Mapping[str, str]): Mapping of alias to named attribute.
            issue_date (pd.Period): Issue date of the bond.
            maturity_date (pd.Period): Maturity date of the bond.
            coupon_rate (float): Coupon rate.
            coupon_frequency (int): Coupon frequency per year, [0, 1, 2, 4, 12].
            face_value (float): Face value of the bond.
            bond_cash_flow (BondCashFlow | None): Cash flow of the bond.
            market_price (float): Market price (dirty value).
            amortized_price (float): Amortized price (dirty value).
            yield_curve (YieldCurve): Yield curve.
            extra_spread (float): Extra spread applied on top of the yield curve.
            default_risk (DefaultRisk | DefaultRiskParams | None): Default risk.
            entry_date (pd.Period | None): Entry date; defaults to the period at initialization.
            output_variable_tag (str): Tag applied to bond variables in projection output.
            output_variable_name_overrides (Mapping[str, str] | None): Maps trajectory fields to output names.
            check_mode (CheckMode): Check mode, defaults to `GLOBAL_CHECK_MODE`.
        """
        super().__init__(model_engine=model_engine, asset_id=asset_id, entry_date=entry_date, currency=currency,
                         attr_aliases=attr_aliases, **kwargs)
        self._qty: float = qty
        self._params: BondParameters = BondParameters(issue_date=issue_date, maturity_date=maturity_date,
                                                      coupon_rate=coupon_rate, coupon_frequency=coupon_frequency,
                                                      face_value=face_value, issue_price=issue_price)
        self._market_price: float = market_price
        self._amortized_price: float = amortized_price
        self._yield_curve: YieldCurve = yield_curve
        self._default_risk: DefaultRisk | DefaultRiskParams | None = default_risk
        self._cash_flow: float = 0.0
        self._coupon: float = 0.0
        self._principal: float = 0.0
        self._recovery: float = 0.0
        self._credit_loss: float = 0.0
        self._interest: float = 0.0
        self._purchase_amount: float = 0.0
        self._sale_proceeds: float = 0.0
        self._logger = model_engine.logger if model_engine else None
        # Compose with specialized components
        self._cash_flow_gen = BondCashFlowGenerator(bond_params=self._params, bond_cash_flow=bond_cash_flow)
        self._amortizer = BondAmortizer(cash_flow_generator=self._cash_flow_gen)
        self._amortizer.amortize(start_date=self.period, start_price=self._amortized_price)
        self._pricer = BondPricer(cash_flow_generator=self._cash_flow_gen)

        if extra_spread is None or math.isnan(extra_spread):
            extra_spread = self._pricer.solve_z_spread(valn_date=self.period, price=self._market_price,
                                                       spot=self._yield_curve.spot)
        else:
            calc_price = self._pricer.calculate_price(self.period, discount_rate=self._yield_curve.spot + extra_spread,
                                                      discount_rate_kind="spot")
            if not math.isclose(self._market_price, calc_price, rel_tol=1e-6, abs_tol=1e-8):
                check_mode.emit(f"Bond {asset_id}: market_price {self._market_price:.4f} != calculated {calc_price:.4f}"
                                f" (extra_spread={extra_spread:.6f}).", logger=self._logger)
        self.extra_spread: float = extra_spread
        self._aci: float = self._cash_flow_gen.get_accrued_interest(self.period)

        # Initialize trajectory
        self._trajectory: BondTrajectory = BondTrajectory(model_engine=model_engine, owner=asset_id,
                                                          tag=output_variable_tag, names=output_variable_name_overrides)

        t = self.time
        traj = self._trajectory
        traj.extra_spread[t] = self.extra_spread
        traj.market_price[t] = self._market_price
        traj.amortized_price[t] = self._amortized_price
        traj.qty_ad[t] = self._qty
        traj.market_value_ad[t] = self._market_price * self._qty
        traj.amortized_cost_ad[t] = self._amortized_price * self._qty
        traj.accrued_interest_ad[t] = self._aci * self._qty

    @property
    def params(self) -> BondParameters:
        return self._params

    @property
    def qty(self) -> float:
        return self._qty

    @property
    def qty_prev(self) -> float:
        return self._trajectory.qty_ad[self.time - 1] if self.time > 0 else float("nan")

    @property
    @time_guard("_time_marker", require_offset=0)
    def qty_bd(self) -> float:
        return self._trajectory.qty_bd[self.time]

    @property
    def market_price(self) -> float:
        return self._market_price

    @property
    def amortized_price(self) -> float:
        return self._amortized_price

    @property
    def market_value(self) -> float:
        """float: Market value of the bond asset."""
        return self._market_price * self._qty

    @property
    def market_value_prev(self) -> float:
        """float: Market value of the bond asset for the previous period's closing value."""
        return self._trajectory.market_value_ad[self.time - 1] if self.time > 0 else float("nan")

    @property
    @time_guard("_time_marker", require_offset=0)
    def market_value_bd(self) -> float:
        """float: Market value of the bond asset before dealing."""
        return self._trajectory.market_value_bd[self.time]

    @property
    def amortized_cost(self) -> float:
        """float: Amortized cost of the bond asset."""
        return self._amortized_price * self._qty

    @property
    def amortized_cost_prev(self) -> float:
        """float: Amortized cost of the bond asset for the previous period's closing value."""
        return self._trajectory.amortized_cost_ad[self.time - 1] if self.time > 0 else float("nan")

    @property
    @time_guard("_time_marker", require_offset=0)
    def amortized_cost_bd(self) -> float:
        """float: Amortized cost of the bond asset before dealing."""
        return self._trajectory.amortized_cost_bd[self.time]

    @property
    @time_guard("_time_marker", require_offset=0)
    def accrued_interest(self) -> float:
        """float: Accrued interest of the bond asset."""
        return self._aci * self._qty

    @time_guard("_time_marker", require_offset=0)
    def get_accrued_interest(self, day_adj: float | None = None) -> float:
        """
        Get the accrued interest (ex-coupon) as at end of a specific month.

        Args:
            day_adj (float): A number between 0 and 1 to take into account the day adjustment for coupon interest
                accrual at month end; 0 and 1 means that coupon day is at the beginning and end of month, respectively.
                If omitted (None), will use `params.maturity.day / ref_date.days_in_month`.
        Returns:
            float: Accrued interest (ex-coupon) as at end of the month.

        Raises:
            ValueError: If `day_adj` is not between 0 and 1.
        """
        return self.cash_flow_generator.get_accrued_interest(self.period, day_adj=day_adj) * self._qty

    def get_amortization_rate(self, kind: Literal["nominal", "effective"]) -> float:
        return self._amortizer.get_amortization_rate(kind=kind)

    @property
    def cash_flow_generator(self) -> BondCashFlowGenerator:
        """BondCashFlowGenerator: Cash flow generator for the bond."""
        return self._cash_flow_generator

    @property
    def pricer(self) -> BondPricer:
        """BondPricer: Pricer for the bond."""
        return self._pricer

    @property
    def os_term_m(self) -> int | None:
        if self._params.issue_ym <= self.period <= self._params.maturity_ym:
            return (self._params.maturity_ym - self.period).n  # gives: n, n-1, ..., 1, 0 during lifespan
        return None

    def is_alive(self, at: Literal["bop", "eop"], /) -> bool:
        return (self._params.issue_ym <= self.period < self._params.maturity_ym) if at == "eop" else (
                self._params.issue_ym < self.period <= self._params.maturity_ym)

    def _calculate_price(self) -> float:
        if math.isclose(self.extra_spread, 0.0):
            rate, kind = self._yield_curve.discount, "discount"
        else:
            rate, kind = self._yield_curve.spot + self.extra_spread, "spot"
        return self._pricer.calculate_price(self.period, discount_rate=rate, discount_rate_kind=kind)

    def calculate_risk_metrics(self, eff_dur_delta) -> BondRiskMetrics:
        """
        Calculate all risk metrics for the bond.

        Args:
            eff_dur_delta (float): Delta yield curve for effective duration calculation.

        Returns:
            BondRiskMetrics: BondRiskMetrics object.
        """
        if math.isclose(self.extra_spread, 0.0):
            spot = self._yield_curve.spot
        else:
            spot = self._yield_curve.spot + self.extra_spread
        return self._pricer.calculate_risk_metrics(
            valn_date=self.period, price=self._market_price, spot=spot, eff_dur_delta=eff_dur_delta)

    def _on_time_change(self) -> None:
        self._cash_flow = 0.0
        self._coupon: float = 0.0
        self._principal: float = 0.0
        self._recovery: float = 0.0
        self._credit_loss: float = 0.0
        self._interest: float = 0.0
        self._purchase_amount = 0.0
        self._sale_proceeds = 0.0

    @time_guard("_time_marker", require_offset=-1, mark=True)
    def roll_forward(self, *, extra_spread: float | None = None, check_mode: CheckMode = GLOBAL_CHECK_MODE,
                     **kwargs) -> None:
        """
        Roll the bond forward one period, updating quantity, prices, and cash flows.

        Args:
            extra_spread (float | None): Extra (or residual) spread applied on top of rates based on the risk-free curve
                and `Spread` assumption; if None, the previous value is retained.
            check_mode (CheckMode): Check mode, defaults to `GLOBAL_CHECK_MODE`.

        """
        t, p = self.time, self.period

        if not self.is_alive("bop"):
            self._qty = 0
            self._market_price = 0
            self._amortized_price = 0
            self._aci = 0
            return

        if extra_spread is not None:
            self.extra_spread = extra_spread

        qty_st = self._qty
        coupon = self._cash_flow_gen.get_coupon(p)
        principal = self._cash_flow_gen.get_principal(p)
        interest = self._amortizer.get_interest(p)
        amortized_price = self._amortizer.get_price(p)

        default_risk = self._default_risk
        if default_risk is None:
            cpd, lgd, qty_def, ead = 0, 0, 0, 0
        else:
            cpd = default_risk.cond_prob_of_default
            lgd = default_risk.loss_given_default
            qty_def = (qty_st * cpd) if default_risk.affects_decrement else 0
            ead_kind = default_risk.exposure_kind
            if ead_kind == "amortized_cost":
                ead = amortized_price + coupon + principal  # alternatively, amortized_price_st + interest
            elif ead_kind == "cash_flow":
                ead = coupon + principal
            else:
                check_mode.emit(f"{self._asset_id}: unknown EAD kind '{ead_kind}', expected "
                                f"('amortized_cost', 'cash_flow').", logger=self._logger)
                ead = 0

        self._coupon = (1 - cpd) * coupon * qty_st
        self._principal = (1 - cpd) * principal * qty_st
        self._recovery = cpd * (1 - lgd) * ead * qty_st
        self._credit_loss = cpd * lgd * ead * qty_st
        self._interest = interest * qty_st

        # decrement
        qty = qty_st - qty_def  # survival
        qty, qty_mat = (0, qty) if (p == self._params.maturity_ym) else (qty, 0)

        # store calculated results
        self._qty = qty
        self._cash_flow = self._coupon + self._principal + self._recovery
        self._amortized_price = amortized_price
        self._market_price = self._calculate_price()
        self._aci = self._cash_flow_gen.get_accrued_interest(p)

        traj = self._trajectory
        traj.extra_spread[t] = self.extra_spread
        traj.market_price[t] = self._market_price
        traj.amortized_price[t] = self._amortized_price
        traj.qty_default[t] = qty_def
        traj.qty_maturity[t] = qty_mat
        traj.qty_bd[t] = self._qty
        traj.qty_ad[t] = self._qty
        market_value = self._market_price * self._qty
        traj.market_value_bd[t] = market_value
        traj.market_value_ad[t] = market_value
        amortized_cost = self._amortized_price * self._qty
        traj.amortized_cost_bd[t] = amortized_cost
        traj.amortized_cost_ad[t] = amortized_cost
        traj.coupon[t] = self._coupon
        traj.principal[t] = self._principal
        traj.recovery[t] = self._recovery
        traj.credit_loss[t] = self._credit_loss
        traj.cash_flow[t] = self._cash_flow
        traj.interest[t] = self._interest
        accrued_interest = self._aci * self._qty
        traj.accrued_interest_bd[t] = accrued_interest
        traj.accrued_interest_ad[t] = accrued_interest

    @property
    @time_guard("_time_marker", require_offset=0)
    def cash_flow(self) -> float:
        """float: Current-period cash flow, equal to `coupon` + `principal` + `recovery`"""
        return self._cash_flow

    @property
    @time_guard("_time_marker", require_offset=0)
    def coupon(self) -> float:
        """float: Current-period cash coupon (default-adjusted)"""
        return self._coupon

    @property
    @time_guard("_time_marker", require_offset=0)
    def principal(self) -> float:
        """float: Current-period cash principal (default-adjusted)"""
        return self._principal

    @property
    @time_guard("_time_marker", require_offset=0)
    def recovery(self) -> float:
        """float: Current-period cash recovery (on default)"""
        return self._recovery

    @property
    @time_guard("_time_marker", require_offset=0)
    def credit_loss(self) -> float:
        """float: Current-period credit loss (amortization basis), conceptually equal to `PD * LGD * EAD`,
            amortized_cost(t) = amortized_cost(t-1) + interest - cash_flow - credit_loss"""
        return self._credit_loss

    @property
    @time_guard("_time_marker", require_offset=0)
    def interest(self) -> float:
        """float: Current-period interest (amortization basis)"""
        return self._interest

    def buy_proportion(self, check_mode: CheckMode = GLOBAL_CHECK_MODE, *args, **kwargs) -> None:
        """
        Not allowed for bonds. Raises NotImplementedError.

        Args:
            check_mode (CheckMode): Check mode, defaults to `GLOBAL_CHECK_MODE`.

        Raises:
            NotImplementedError: Always.
        """
        check_mode.emit(f"{self._asset_id}: can not buy proportion.", errortype=NotImplementedError,
                        logger=self._logger)

    @time_guard("_time_marker", require_offset=0)
    def sell_proportion(self, proportion: float, check_mode: CheckMode = GLOBAL_CHECK_MODE) -> None:
        """
        Sell a proportion of existing bonds.

        Args:
            proportion (float): Proportion to sell.
            check_mode (CheckMode): Check mode, defaults to `GLOBAL_CHECK_MODE`.

        Raises:
            ValueError: If propn is negative.
        """
        if not self.is_alive("eop") or math.isclose(proportion, 0):
            return
        if proportion < 0:
            check_mode.emit(f"{self._asset_id}: can not sell negative proportion {proportion=:.4f}.", logger=self._logger)
            return
        if proportion > 1:
            check_mode.emit(f"{self._asset_id}: can not sell >100% proportion {proportion=:.4f}.", logger=self._logger)
            return
        qty = self._qty * proportion
        self._qty -= qty
        self._sale_proceeds += self._market_price * qty
        t = self.time
        traj = self._trajectory
        traj.qty_ad[t] = self._qty
        traj.market_value_ad[t] = self.market_value
        traj.amortized_cost_ad[t] = self.amortized_cost
        traj.sale_proceeds[t] = self._sale_proceeds
        traj.accrued_interest_ad[t] = self.accrued_interest

    def buy_profile(self, scale: float, check_mode: CheckMode = GLOBAL_CHECK_MODE) -> Self | None:
        """
        Scale the bond profile by a factor.

        Args:
            scale (float): Scaling factor.
            check_mode (CheckMode): Check mode, defaults to `GLOBAL_CHECK_MODE`.

        Raises:
            ValueError: If scale is negative.
        """
        if not self.is_alive("eop") or math.isclose(scale, 0):
            return None
        if scale < 0:
            check_mode.emit(f"'{self._asset_id}': can not buy negative scale {scale:.4f}.", logger=self._logger)
            return None
        if not math.isclose(self._amortized_price, self._market_price, rel_tol=1e-6, abs_tol=1e-8):
            check_mode.emit(f"'{self._asset_id}': can not buy profile, market price {self._market_price:.4f}"
                            f" != amortized price {self._amortized_price:.4f}.", logger=self._logger)
            return None
        self._qty *= scale
        self._purchase_amount = self._market_price * self._qty
        t = self.time
        traj = self._trajectory
        traj.qty_ad[t] = self._qty
        traj.purchase_amount[t] = self._purchase_amount
        traj.market_value_ad[t] = self.market_value
        traj.amortized_cost_ad[t] = self.amortized_cost
        traj.accrued_interest_ad[t] = self.accrued_interest
        return self

    @property
    def purchase_amount(self) -> float:
        """float: Cash paid to purchase the bond position during the period."""
        return self._purchase_amount

    @property
    def sale_proceeds(self) -> float:
        """float: Cash received from selling the bond position during the period."""
        return self._sale_proceeds

    @property
    def trajectory(self) -> BondTrajectory:
        """BondTrajectory: Trajectory of the bond asset."""
        return self._trajectory

    def validate(self, mode: CheckMode = GLOBAL_CHECK_MODE, rel_tol: float = 1e-6, abs_tol: float = 1e-8) -> None:
        if mode is CheckMode.IGNORE or self.time == 0:
            return
        if not math.isclose(self.cash_flow, self.coupon + self.principal + self.recovery,
                            rel_tol=rel_tol, abs_tol=abs_tol):
            mode.emit(
                f"time {self.time} - {self._asset_id} - FAILED: 'cash_flow == coupon + sale_proceeds + recovery'; "
                f"cash_flow={self.cash_flow:.4f}, coupon={self.coupon:.4f}, principal={self.principal:.4f}, "
                f"recovery={self.recovery:.4f}", logger=self._logger)
        if not math.isclose(self.market_value_bd + self.purchase_amount - self.sale_proceeds, self.market_value,
                            rel_tol=rel_tol, abs_tol=abs_tol):
            mode.emit(
                f"time {self.time} - {self._asset_id} - FAILED: "
                f"'market_value_bd + purchase_amount - sale_proceeds == market_value'; "
                f"market_value_bd={self.market_value_bd:.4f}, purchase_amount={self.purchase_amount:.4f}, "
                f"sale_proceeds={self.sale_proceeds:.4f}, market_value={self.market_value:.4f}", logger=self._logger)
        if not math.isclose(self.market_value_bd - self.market_value, self.market_price * (self.qty_bd - self.qty),
                            rel_tol=rel_tol, abs_tol=abs_tol):
            mode.emit(
                f"time {self.time} - {self._asset_id} - FAILED: "
                f"'market_value_bd - market_value == market_price * (qty_bd - qty)'; "
                f"market_value_bd={self.market_value_bd:.4f}, market_value={self.market_value:.4f}, "
                f"market_price={self.market_price:.4f}, qty_bd={self.qty_bd:.4f}, qty={self.qty:.4f}",
                logger=self._logger)
        if not math.isclose(self.amortized_cost_bd - self.amortized_cost_prev,
                            self.interest - self.cash_flow - self.credit_loss,
                            rel_tol=rel_tol, abs_tol=abs_tol):
            mode.emit(
                f"time {self.time} - {self._asset_id} - FAILED: "
                f"'amortized_cost_bd - amortized_cost_prev == interest - cash_flow - credit_loss'; "
                f"amortized_cost_bd={self.amortized_cost_bd:.4f}, amortized_cost_prev={self.amortized_cost_prev:.4f}, "
                f"interest={self.interest:.4f}, cash_flow={self.cash_flow:.4f}, credit_loss={self.credit_loss:.4f}",
                logger=self._logger)
        if math.isclose(self.purchase_amount, 0) and math.isclose(self.sale_proceeds, 0):
            if not math.isclose(self.amortized_cost_bd, self.amortized_cost, rel_tol=rel_tol, abs_tol=abs_tol):
                mode.emit(
                    f"time {self.time} - {self._asset_id} - FAILED: 'amortized_cost == amortized_cost'; "
                    f"amortized_cost_bd={self.amortized_cost_bd:.4f}, amortized_cost={self.amortized_cost:.4f}",
                    logger=self._logger)
        elif math.isclose(self.sale_proceeds, 0):
            if not math.isclose(self.amortized_cost_bd + self.purchase_amount, self.amortized_cost,
                                rel_tol=rel_tol, abs_tol=abs_tol):
                mode.emit(
                    f"time {self.time} - {self._asset_id} - FAILED: "
                    f"'amortized_cost_bd + purchase_amount == amortized_cost'; "
                    f"amortized_cost_bd={self.amortized_cost_bd:.4f}, purchase_amount={self.purchase_amount:.4f}, "
                    f"amortized_cost={self.amortized_cost:.4f}", logger=self._logger)
        elif math.isclose(self.purchase_amount, 0):
            if not math.isclose(self.amortized_cost_bd * self.market_value / self.market_value_bd, self.amortized_cost,
                                rel_tol=rel_tol, abs_tol=abs_tol):
                mode.emit(
                    f"time {self.time} - {self._asset_id} - FAILED: "
                    f"'amortized_cost_bd * market_value / market_value_bd == amortized_cost'; "
                    f"amortized_cost_bd={self.amortized_cost_bd:.4f}, market_value={self.market_value:.4f}, "
                    f"market_value_bd={self.market_value_bd}, amortized_cost={self.amortized_cost:.4f}",
                    logger=self._logger)
