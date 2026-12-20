import math
import numpy as np
import pandas as pd
import warnings
from collections.abc import Mapping
from typing import Self, Literal

from vates._core import ProjModelEngine, time_synchronized
from vates.finmath import convert_interest_rates
from vates.alm.econs import Currency, YieldCurve, DefaultRisk, DefaultRiskParams
from vates.alm.assets.bond import Bond
from vates.alm.assets._bond_component import BondParameters, BondCashFlow, BondCashFlowGenerator, BondPricer


_MISSING: object = object()

@time_synchronized("model_engine")
class BondBuilder:
    """
    Builder for creating and initializing Bond objects.
    """

    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`

    def __init__(
        self,
        *,
        model_engine: ProjModelEngine,
        asset_id: str,
        currency: Currency,
        qty: float,
        issue_date: pd.Period,
        maturity_date: pd.Period,
        coupon_frequency: int,
        face_value: float,
        issue_price: float = float("nan"),
        yield_curve: YieldCurve,
        default_risk: DefaultRisk | None,
        entry_date: pd.Period | None = None,
        measure_to_attr: Mapping[str, str] | None = None,
        bond_cash_flow: BondCashFlow | dict[str, np.ndarray] | None = None,
        coupon_rate: float| None = None,
        amortized_price: float| None = None,
        market_price: float| None = None,
        extra_spread: float| None = None,
        output_variable_tag: str = "bond",
        output_variable_name_overrides: Mapping[str, str] | None = None,
        **kwargs
    ):
        """
        Initialize a BondBuilder with all required bond and market parameters.

        Args:
            model_engine: Model engine object.
            asset_id (str): Asset identifier.
            entry_date (pd.Period | None): Entry date; defaults to the period at initialization.
            measure_to_attr (Mapping[str, str]): Mapping of measure to named attribute.
            currency (Currency): Currency.
            qty (float): Number of units.
            default_risk (DefaultRisk | DefaultRiskParams | None): Default risk.
            issue_date (pd.Period): Issue date of the bond.
            maturity_date (pd.Period): Maturity date of the bond.
            coupon_frequency (int): Coupon frequency per year, [0, 1, 2, 4, 12].
            face_value (float | None): Face value of the bond.
            bond_cash_flow (BondCashFlow | dict[str, np.ndarray] | None): Cash flow of the bond.
            coupon_rate (float | None): Coupon rate.
            market_price (float | None): Market price (dirty value).
            yield_curve (YieldCurve): Yield curve.
            extra_spread (float): Extra (or residual) spread applied on top of the yield curve. It may be specified for
                profile bonds (usually 0), calibrated to the observed market price for existing bonds, or set to 0 for
                risk-neutral valuation.
            amortized_price (float | None): Amortized cost price (dirty value).
            output_variable_tag (str): Tag applied to bond variables in projection output.
            output_variable_name_overrides (Mapping[str, str] | None): Maps trajectory fields to output names.
        """
        self.model_engine: ProjModelEngine = model_engine
        self.asset_id: str = asset_id
        self.measure_to_attr: Mapping[str, str] | None = measure_to_attr
        self.currency: Currency = currency
        self.qty: float = qty
        self.issue_date: pd.Period = issue_date
        self.maturity_date: pd.Period = maturity_date

        self.coupon_frequency: int = coupon_frequency
        self.face_value: float = face_value
        self.issue_price: float = issue_price

        if bond_cash_flow is None or isinstance(bond_cash_flow, BondCashFlow):
            self.bond_cash_flow: BondCashFlow | None = bond_cash_flow
        elif isinstance(bond_cash_flow, dict):
            self.bond_cash_flow: BondCashFlow | None = BondCashFlow(**bond_cash_flow)
        else:
            raise TypeError(f"'{self.asset_id}': invalid type of 'cash_flow', expected ('BondCashFlow', 'dict').")

        self.yield_curve: YieldCurve = yield_curve
        self.default_risk: DefaultRisk | DefaultRiskParams | None = default_risk
        self.entry_date: pd.Period | None = entry_date

        self.coupon_rate: float | None = coupon_rate
        self.amortized_price: float | None = amortized_price
        self.market_price: float | None = market_price
        self.extra_spread: float | None = extra_spread
        self.output_variable_tag: str = output_variable_tag
        self.output_variable_name_overrides: Mapping[str, str] | None = output_variable_name_overrides
        self._kwargs: dict = kwargs

    @property
    def _params(self) -> BondParameters:
        if self.coupon_rate is None or math.isnan(self.coupon_rate):
            raise ValueError(f'{self.asset_id}: coupon_rate not specified.')
        return BondParameters(
            issue_date=self.issue_date,
            maturity_date=self.maturity_date,
            coupon_rate=self.coupon_rate,
            coupon_frequency=self.coupon_frequency,
            face_value=self.face_value,
            issue_price=self.issue_price,
        )

    def _make_cash_flow_gen(self, params: BondParameters | object = _MISSING) -> BondCashFlowGenerator:
        if params is _MISSING:
            params = self._params
        return BondCashFlowGenerator(bond_params=params, bond_cash_flow=self.bond_cash_flow)

    def _make_pricer(self, params: BondParameters | object = _MISSING) -> BondPricer:
        if params is _MISSING:
            params = self._params
        return BondPricer(cash_flow_generator=self._make_cash_flow_gen(params=params))

    def _make_spot_rates(self, plus: float | object = _MISSING) -> np.ndarray:
        if plus is _MISSING:
            plus = self.extra_spread
        if plus is None or math.isnan(plus):
            raise ValueError(f'{self.asset_id}: `extra_spread` not specified.')
        if math.isclose(plus, 0.0):
            return self.yield_curve.spot
        return self.yield_curve.spot + plus

    def derive_coupon_rate(self) -> Self:
        """
        Derive coupon rate based on yields at the point of purchase, assuming bond is purchased at par.
        """
        if self.coupon_frequency == 0:
            if math.isnan(self.issue_price):
                raise ValueError(f'{self.asset_id}: `issue_price` not specified.')
            self.coupon_rate = self.face_value / self.issue_price - 1
            return self

        if self.extra_spread is None or math.isnan(self.extra_spread):
            self.extra_spread = 0.0
            warnings.warn(f'{self.asset_id}: `extra_spread` not specified, defaults to 0.')

        spot = self._make_spot_rates()
        n_months = (pd.Period(self.maturity_date, freq="M") - pd.Period(self.issue_date, freq="M")).n
        par_yield = convert_interest_rates(
            spot, interval_unit="M", from_kind="spot", to_kind="par", coupon_frequency=self.coupon_frequency)[n_months]
        self.coupon_rate = float(par_yield)

        return self

    def calculate_market_price(self) -> Self:
        """
        Calculate the market price using the current spread assumptions.
        """
        pricer = self._make_pricer()
        self.market_price = pricer.calculate_price(self.period, discount_rate=self._make_spot_rates(),
                                                   discount_rate_kind="spot")
        return self

    def risk_neutralize(self, adjust_via: Literal["face_value", "prob_of_default"]) -> Self:
        """
        Set `extra_spread` to zero and adjust cash flows to match the market price.

        Args:
            adjust_via (Literal["face_value", "prob_of_default"]): Adjust cash flow via face_value or prob_of_default.
        """
        price = self.market_price
        if price is None or math.isnan(price):
            raise ValueError(f"'{self.asset_id}': market_price need to be set first.")
        self.extra_spread = 0.0
        pricer = self._make_pricer()
        pv = pricer.calculate_price(self.period, discount_rate=self._make_spot_rates(), discount_rate_kind="spot")
        scale = price / pv
        if adjust_via == "face_value":
            self.face_value *= scale  # scale face_value that makes market_price
            if self.bond_cash_flow is not None:
                self.bond_cash_flow = BondCashFlow(coupon=self.bond_cash_flow.coupon * scale,
                                                   principal=self.bond_cash_flow.principal * scale,
                                                   accrued_interest=self.bond_cash_flow.accrued_interest * scale)
        elif adjust_via == "prob_of_default":
            if self.default_risk is not None:
                warnings.warn(f"'{self.asset_id}': '{self.default_risk.risk_id}' will be overwritten.")
            self.default_risk = DefaultRiskParams(risk_id=self.asset_id, affects_decrement=False,
                                                  loss_given_default=1.0, exposure_kind="cash_flow",
                                                  cond_prob_of_default=1 - scale)  # => price = pv * (1 - PD)
        return self

    def calibrate_prob_of_default(self, credit_spread: float) -> Self:
        """
        Creates a `DefaultRiskParams` object for the bond's `default_risk`, and calibrate probability of default
        to be consistent with the credit spread. Not affects decrement.

        The `DefaultRiskParams` are set up using follows parameters:
            cond_prob_of_default (CPD): calibrate it to be consistent with `credit_spread`
            exposure_at_risk_kind: "cash_flow"
            affects_decrement: False => no decrement
            loss_given_default (LGD): 1.0 => cash recovery = 0.0

        Args:
            credit_spread (float): component that compensates credit risk
        """
        if isinstance(self.default_risk, DefaultRisk):
            raise ValueError(f"'{self.asset_id}': '{self.default_risk.risk_id}' is not allowed to modify.")
        price = self.market_price
        if price is None or math.isnan(price):
            raise ValueError(f"'{self.asset_id}': market_price need to be set first.")
        pricer = self._make_pricer()
        z_spread = pricer.solve_z_spread(self.period, price=price, spot=self._make_spot_rates(plus=0.0))
        pv = pricer.calculate_price(valn_date=self.period, discount_rate_kind="spot",
                                    discount_rate=self._make_spot_rates(plus=z_spread - credit_spread))
        self.default_risk = DefaultRiskParams(risk_id=self.asset_id, affects_decrement=False,
                                              loss_given_default=1.0, exposure_kind="cash_flow",
                                              cond_prob_of_default=1 - price / pv)  # => price = pv * (1 - PD)
        return self

    def build(self, pipeline: list[str | tuple[str, dict]] | None = None) -> Bond:
        """
        Build and return a fully initialized Bond object.

        Returns:
            Bond: The constructed Bond object.

        Raises:
            ValueError: If required data is missing or timing constraints are violated.
        """
        pipeline = pipeline or []
        if not isinstance(pipeline, list):
            raise TypeError(f"'{self.asset_id}': Invalid type of pipeline {type(pipeline)}, expected 'list' or 'str'")

        for step in pipeline:
            if isinstance(step, str):
                name, kwargs = step.lower(), {}
            elif isinstance(step, tuple):
                name, kwargs = step[0].lower(), step[1]
            else:
                raise TypeError(f"'{self.asset_id}': Invalid type of pipeline {type(step)}, expected 'str' or 'dict'")
            if name in ('calculate_market_price', 'market_price'):
                self.calculate_market_price()
            elif name in ('derive_coupon_rate', 'calculate_coupon_rate', 'coupon_rate'):
                self.derive_coupon_rate()
            elif name in ('risk_neutralization', 'risk_neutralize'):
                self.risk_neutralize(**kwargs)
            elif name in ('calibrate_prob_of_default', 'prob_of_default'):
                self.calibrate_prob_of_default(**kwargs)
            else:
                warnings.warn(f"{type(self).__name__}: '{name}' is ignored as no method matches.")

        # Validate required data
        if self.coupon_rate is None or math.isnan(self.coupon_rate):
            raise ValueError(f"'{self.asset_id}': coupon_rate is not yet set.")
        if self.market_price is None or math.isnan(self.market_price):
            raise ValueError(f"'{self.asset_id}': market_price is not yet set.")
        if self.amortized_price is None or math.isnan(self.amortized_price):
            raise ValueError(f"'{self.asset_id}': amortized_price is not yet set.")

        # Create the bond
        return Bond(
            model_engine=self.model_engine,
            asset_id=self.asset_id,
            measure_to_attr=self.measure_to_attr,
            currency=self.currency,
            qty=self.qty,
            issue_date=self.issue_date,
            maturity_date=self.maturity_date,
            coupon_rate=self.coupon_rate,
            coupon_frequency=self.coupon_frequency,
            face_value=self.face_value,
            issue_price=self.issue_price,
            bond_cash_flow=self.bond_cash_flow,
            market_price=self.market_price,
            extra_spread=self.extra_spread,
            amortized_price=self.amortized_price,
            yield_curve=self.yield_curve,
            default_risk=self.default_risk,
            entry_date=self.entry_date,
            output_variable_tag=self.output_variable_tag,
            output_variable_name_overrides=self.output_variable_name_overrides,
            **self._kwargs
        )