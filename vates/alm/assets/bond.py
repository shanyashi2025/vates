import math
import pandas as pd
import warnings
from collections.abc import Mapping
from typing import Literal, Self

from vates._core import ProjModelEngine, TDimVariable, make_proj_variable
from vates.global_conf import GLOBAL_CHECK_MODE, CheckMode
from vates.utils import transition, maybe_raise_on_compare
from vates.alm.econs import Currency, YieldCurve, DefaultRisk, DefaultRiskParams
from vates.alm.assets.asset_base import BaseAsset, AssetPhase
from vates.alm.assets._bond_component import (BondParameters, BondCashFlow, BondCashFlowGenerator, BondAmortizer,
                                              BondPricer, BondRiskMetrics)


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
    __slots__ = ('_qty', '_params', '_market_price', '_amortized_price', '_yield_curve', 'extra_spread',
                 '_default_risk', '_cash_flow', '_coupon', '_principal', '_recovery', '_credit_loss', '_interest',
                 '_purchase_amount', '_sale_proceeds', '_cash_flow_gen', '_amortizer', '_pricer', '_n_clone',
                 'tdv_qty_default', 'tdv_qty_maturity', 'tdv_qty_bd', 'tdv_qty_ad', 'tdv_cash_flow', 'tdv_extra_spread',
                 'tdv_coupon', 'tdv_principal', 'tdv_recovery', 'tdv_credit_loss', 'tdv_interest', 'tdv_market_price',
                 'tdv_amortized_price', 'tdv_market_value_bd', 'tdv_amortized_cost_bd', 'tdv_market_value_ad',
                 'tdv_amortized_cost_ad', 'tdv_purchase_amount', 'tdv_sale_proceeds',)

    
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
        is_profile: bool = False,
        qty: float = 1.0,
        currency: Currency | None = None,
        bond_cash_flow: BondCashFlow | None = None,
        default_risk: DefaultRisk | DefaultRiskParams | None = None,
        entry_date: pd.Period | None = None,
        **kwargs
    ):
        """
        Initialize a Bond asset.

        Args:
            asset_id (str): Asset identifier.
            is_profile (bool): Ture if profile asset, False if existing asset.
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
        """
        super().__init__(model_engine=model_engine, asset_id=asset_id, is_profile=is_profile,
                         entry_date=entry_date, currency=currency, attr_aliases=attr_aliases, **kwargs)
        self._qty: float = qty
        self._params: BondParameters = BondParameters(
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_rate=coupon_rate,
            coupon_frequency=coupon_frequency,
            face_value=face_value,
            issue_price=issue_price,
        )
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
        self._n_clone: int = 0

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
                msg = (f"Bond {asset_id}: market_price {self._market_price:.4f} != calculated {calc_price:.4f} "
                       f"(extra_spread={extra_spread:.6f}).")
                if GLOBAL_CHECK_MODE == CheckMode.ERROR:
                    raise ValueError(msg)
                warnings.warn(msg)
        self.extra_spread: float = extra_spread

        # validate profile price
        if is_profile and not math.isclose(self._amortized_price, self._market_price, rel_tol=1e-6, abs_tol=1e-8):
            ValueError(f"Profile bond {self.asset_id}: amortized_price={self._amortized_price:.4f} != "
                       f"market_price={self._market_price:.4f}")

        # Initialize TDepVariable
        create_tdv = lambda name: make_proj_variable(name, model_engine=model_engine, owner=asset_id, tag='bond')
        self.tdv_qty_default: TDimVariable = create_tdv("qty_default")
        self.tdv_qty_maturity: TDimVariable = create_tdv("qty_maturity")
        self.tdv_qty_bd: TDimVariable = create_tdv("qty_bd")
        self.tdv_qty_ad: TDimVariable = create_tdv("qty_ad")
        self.tdv_cash_flow: TDimVariable = create_tdv("cash_flow")
        self.tdv_coupon: TDimVariable = create_tdv("coupon")
        self.tdv_principal: TDimVariable = create_tdv("principal")
        self.tdv_recovery: TDimVariable = create_tdv("recovery")
        self.tdv_credit_loss: TDimVariable = create_tdv("credit_loss")
        self.tdv_interest: TDimVariable = create_tdv("interest")
        self.tdv_extra_spread: TDimVariable = create_tdv("extra_spread")
        self.tdv_market_price: TDimVariable = create_tdv("market_price")
        self.tdv_amortized_price: TDimVariable = create_tdv("amortized_price")
        self.tdv_market_value_bd: TDimVariable = create_tdv("market_value_bd")
        self.tdv_amortized_cost_bd: TDimVariable = create_tdv("amortized_cost_bd")
        self.tdv_market_value_ad: TDimVariable = create_tdv("market_value_ad")
        self.tdv_amortized_cost_ad: TDimVariable = create_tdv("amortized_cost_ad")
        self.tdv_purchase_amount: TDimVariable = create_tdv("purchase_amount")
        self.tdv_sale_proceeds: TDimVariable = create_tdv("sale_proceeds")

        t = self.time
        self.tdv_extra_spread[t] = self.extra_spread
        self.tdv_market_price[t] = self._market_price
        self.tdv_amortized_price[t] = self._amortized_price
        self.tdv_qty_ad[t] = self._qty
        self.tdv_market_value_ad[t] = self.market_price * self._qty
        self.tdv_amortized_cost_ad[t] = self.amortized_price * self._qty

    @property
    def qty(self) -> float:
        return self._qty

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
    def amortized_cost(self) -> float:
        """float: Amortized cost of the bond asset."""
        return self._amortized_price * self._qty

    @property
    def accrued_interest(self) -> float:
        """float: Accrued interest of the bond asset."""
        if not self.is_alive("eop"):
            return 0
        return self._cash_flow_gen.get_accrued_interest(self.period) * self._qty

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
        if self._params.issue_date <= self.period <= self._params.maturity_date:
            return (self._params.maturity_date - self.period).n  # gives: n, n-1, ..., 1, 0 during lifespan
        return None

    def is_alive(self, at: Literal["bop", "eop"], /) -> bool:
        maybe_raise_on_compare(at, must_in=("bop", "eop"))
        return (self._params.issue_date <= self.period < self._params.maturity_date) if at == "eop" else (
                self._params.issue_date < self.period <= self._params.maturity_date)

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

    @transition(require_all=AssetPhase.FINALIZED, require_offset=-1, require_not=AssetPhase.ROLLED, mark=AssetPhase.ROLLED)
    def roll_forward(self, *, extra_spread: float | None = None, **kwargs) -> None:
        """
        Roll the bond forward one period, updating quantity, prices, and cash flows.

        Args:
            extra_spread (float | None): Extra (or residual) spread applied on top of rates based on the risk-free curve
                and `Spread` assumption; if None, the previous value is retained.

        """
        t, p = self.time, self.period

        if not self.is_alive("bop"):
            self._qty = 0
            self._market_price = 0
            self._amortized_price = 0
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
            mpd = 0
            lgd = 0
            qty_default = 0
            ead = 0
        else:
            mpd = default_risk.marginal_prob_of_default
            lgd = default_risk.loss_given_default
            qty_default = (qty_st * mpd) if default_risk.is_affect_decrement else 0
            ead_kind = default_risk.exposure_kind
            if ead_kind == "amortized_cost":
                ead = amortized_price + coupon + principal  # alternatively, amortized_price_st + interest
            elif ead_kind == "cash_flow":
                ead = coupon + principal
            else:
                warnings.warn(f"Unknown EAD kind: '{ead_kind}', expected ('amortized_cost', 'cash_flow').")
                ead = 0

        self._coupon = (1 - mpd) * coupon * qty_st
        self._principal = (1 - mpd) * principal * qty_st
        self._recovery = mpd * (1 - lgd) * ead * qty_st
        self._credit_loss = mpd * lgd * ead * qty_st
        self._interest = interest * qty_st

        # decrement
        qty = qty_st - qty_default  # survival
        qty, qty_maturity = (0, qty) if (p == self._params.maturity_date) else (qty, 0)

        # store calculated results
        self._qty = qty
        self._cash_flow = self._coupon + self._principal + self._recovery
        self._amortized_price = amortized_price
        self._market_price = self._calculate_price()

        # Update arrays
        self.tdv_extra_spread[t] = self.extra_spread
        self.tdv_market_price[t] = self._market_price
        self.tdv_amortized_price[t] = self._amortized_price
        self.tdv_qty_bd[t] = self._qty
        self.tdv_qty_default[t] = qty_default
        self.tdv_qty_maturity[t] = qty_maturity
        self.tdv_market_value_bd[t] = self._market_price * self._qty
        self.tdv_amortized_cost_bd[t] = self._amortized_price * self._qty
        self.tdv_coupon[t] = self._coupon
        self.tdv_principal[t] = self._principal
        self.tdv_recovery[t] = self._recovery
        self.tdv_credit_loss[t] = self._credit_loss
        self.tdv_cash_flow[t] = self._cash_flow
        self.tdv_interest[t] = self._interest

    @property
    @transition(require_all=AssetPhase.ROLLED)
    def cash_flow(self) -> float:
        """float: Current-period cash flow"""
        return self._cash_flow

    @property
    @transition(require_all=AssetPhase.ROLLED)
    def coupon(self) -> float:
        """float: Current-period cash coupon"""
        return self._coupon

    @property
    @transition(require_all=AssetPhase.ROLLED)
    def principal(self) -> float:
        """float: Current-period cash principal"""
        return self._principal

    @property
    @transition(require_all=AssetPhase.ROLLED)
    def recovery(self) -> float:
        """float: Current-period cash recovery (on default)"""
        return self._recovery

    @property
    @transition(require_all=AssetPhase.ROLLED)
    def credit_loss(self) -> float:
        """float: Current-period credit loss (amortization basis),
            amortized_cost(t) = amortized_cost(t-1) + interest - cash_flow - credit_loss"""
        return self._credit_loss

    @property
    @transition(require_all=AssetPhase.ROLLED)
    def interest(self) -> float:
        """float: Current-period interest (amortization basis)"""
        return self._interest

    def buy_proportion(self, *args, **kwargs) -> None:
        """
        Not allowed for bonds. Raises NotImplementedError.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("Cannot buy bond by scaling existing instance.")

    @transition(require_all=AssetPhase.ROLLED, require_not=AssetPhase.FINALIZED)
    def sell_proportion(self, proportion: float) -> None:
        """
        Sell a proportion of existing bonds.

        Args:
            proportion (float): Proportion to sell.

        Raises:
            ValueError: If propn is negative.
        """
        if not self.is_alive("eop"):
            return
        if proportion < 0: raise ValueError(f"{proportion=:.6f}: can not sell negative proportion of existing bonds.")
        if proportion > 1: raise ValueError(f"{proportion=:.6f}: can not sell >100% proportion of existing bonds.")
        qty = self._qty * proportion
        self._qty -= qty
        self._sale_proceeds += self._market_price * qty

    @transition(require_all=AssetPhase.PROFILE)
    def buy_profile(self, scale: float, *, new_asset_id: str | None = None) -> Self | None:
        """
        Scale the bond profile by a factor.

        Args:
            scale (float): Scaling factor.
            new_asset_id (str): Asset id for new asset.

        Raises:
            ValueError: If scale is negative.
        """
        if not self.is_alive("eop"):
            return None
        if not self._is_profile:
            raise ValueError("This bond object is not a profile.")
        if scale < 0:
            raise ValueError("Can not scale bond profile by a negative number.")

        if new_asset_id is None:
            new_asset_id = self.asset_id + ("" if self._n_clone == 0 else f"_{self._n_clone}")

        qty = self._qty * scale

        clone = self.__class__(
            qty=qty,
            issue_date=self._params.issue_date,
            maturity_date=self._params.maturity_date,
            coupon_rate=self._params.coupon_rate,
            coupon_frequency=self._params.coupon_frequency,
            face_value=self._params.face_value,
            issue_price=self._params.issue_price,
            market_price=self._market_price,
            extra_spread=self.extra_spread,
            amortized_price=self._amortized_price,
            yield_curve=self._yield_curve,
            attr_aliases=self._attr_aliases,
            model_engine=self._model_ref(),
            asset_id=new_asset_id,
            is_profile=False,
            currency=self._currency,
            bond_cash_flow=self._cash_flow_gen.bond_cash_flow,
            default_risk=self._default_risk,
            entry_date=self.period,
        )
        self._copy_dynamic_attrs_to(clone)
        clone._purchase_amount = clone._market_price * qty
        self._n_clone += 1
        return clone

    @property
    def purchase_amount(self) -> float:
        """float: Cash paid to purchase the bond position during the period."""
        return self._purchase_amount

    @property
    def sale_proceeds(self) -> float:
        """float: Cash received from selling the bond position during the period."""
        return self._sale_proceeds

    @transition(require_all=AssetPhase.ROLLED, mark=AssetPhase.FINALIZED)
    def finalize_period(self) -> None:
        """
        Update the bond after dealing, storing quantity and values.
        """
        t = self.time
        self.tdv_qty_ad[t] = self._qty
        self.tdv_market_value_ad[t] = self.market_value
        self.tdv_amortized_cost_ad[t] = self.amortized_cost
        self.tdv_purchase_amount[t] = self._purchase_amount
        self.tdv_sale_proceeds[t] = self._sale_proceeds

    def retrieve_cash_flow(self, t: int) -> float:
        maybe_raise_on_compare(t, must_ge=0, must_le=self.time)
        return self.tdv_cash_flow[t]
