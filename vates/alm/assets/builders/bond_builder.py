import math
import numpy as np
import pandas as pd
import warnings
from collections.abc import Mapping
from typing import Self

from vates._core import ProjModelEngine, time_synchronized
from vates.finmath import convert_interest_rates, solve_ytm, solve_z_spread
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
        yield_curve: YieldCurve,
        default_risk: DefaultRisk | None,
        is_profile: bool,
        entry_date: pd.Period | None = None,
        attr_aliases: Mapping[str, str] | None = None,
        bond_cash_flow: BondCashFlow | dict[str, np.ndarray] | None = None,
        coupon_rate: float = float("nan"),
        amortized_cost_price: float = float("nan"),
        amortization_rate: float = float("nan"),
        market_price: float = float("nan"),
        extra_spread: float = float("nan"),
        **kwargs
    ):
        """
        Initialize a BondBuilder with all required bond and market parameters.

        Args:
            model_engine: Model engine object.
            is_profile (bool): Ture if profile asset, False if existing asset.
            asset_id (str): Asset identifier.
            entry_date (pd.Period | None): Entry date; defaults to the period at initialization.
            attr_aliases (Mapping[str, str]): Mapping of alias to named attribute.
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
            amortized_cost_price (float | None): Amortized cost price (dirty value).
            amortization_rate (float | None): Amortization rate.
        """
        self.model_engine: ProjModelEngine = model_engine
        self.asset_id: str = asset_id
        self.attr_aliases: Mapping[str, str] | None = attr_aliases
        self.currency: Currency = currency
        self.qty: float = qty
        self.issue_date: pd.Period = issue_date
        self.maturity_date: pd.Period = maturity_date

        self.coupon_frequency: int = coupon_frequency
        self.face_value: float = face_value

        if bond_cash_flow is None or isinstance(bond_cash_flow, BondCashFlow):
            self.bond_cash_flow: BondCashFlow | None = bond_cash_flow
        elif isinstance(bond_cash_flow, dict):
            self.bond_cash_flow: BondCashFlow | None = BondCashFlow(**bond_cash_flow)
        else:
            raise TypeError(f"Invalid type of 'cash_flow', expected ('BondCashFlow', 'dict').")

        self.yield_curve: YieldCurve = yield_curve
        self.default_risk: DefaultRisk | DefaultRiskParams | None = default_risk
        self.is_profile: bool = is_profile
        self.entry_date: pd.Period | None = entry_date

        self.coupon_rate: float = coupon_rate
        self.amortized_cost_price: float = amortized_cost_price
        self.amort_rate: float = amortization_rate
        self.market_price: float = market_price
        self.extra_spread: float = extra_spread
        self.extra_kwargs: dict = kwargs

    @property
    def _params(self) -> BondParameters:
        if math.isnan(self.coupon_rate):
            raise ValueError(f'{self.asset_id}: coupon_rate not specified.')
        return BondParameters(
            issue_date=self.issue_date,
            maturity_date=self.maturity_date,
            coupon_rate=self.coupon_rate,
            coupon_frequency=self.coupon_frequency,
            face_value=self.face_value,
        )

    def _make_cash_flow_gen(self, params: BondParameters | object = _MISSING) -> BondCashFlowGenerator:
        if params is _MISSING:
            params = self._params
        return BondCashFlowGenerator(bond_params=params, bond_cash_flow=self.bond_cash_flow)

    def _make_cash_flow(self, params: BondParameters | object = _MISSING) -> np.ndarray:
        if params is _MISSING:
            params = self._params
        cash_flow_gen = self._make_cash_flow_gen(params=params)
        return cash_flow_gen.get_future_cash_flow(self.period)

    def _make_pricer(self, params: BondParameters | object = _MISSING) -> BondPricer:
        if params is _MISSING:
            params = self._params
        return BondPricer(cash_flow_generator=self._make_cash_flow_gen(params=params))

    def _make_spot_rates(self, plus: float | object = _MISSING) -> np.ndarray:
        if plus is _MISSING:
            plus = self.extra_spread
        if plus is None:
            raise ValueError(f'{self.asset_id}: `extra_spread` not specified.')
        if math.isclose(plus, 0.0):
            return self.yield_curve.spot_rates
        return self.yield_curve.spot_rates + plus

    def derive_coupon_rate(self) -> Self:
        """
        Derive coupon rate based on yields at the point of purchase, assuming bond is purchased at par.
        """
        if self.coupon_frequency == 0:
            self.coupon_rate = 0.0
            return self

        if math.isnan(self.extra_spread):
            self.extra_spread = 0.0
            warnings.warn(f'{self.asset_id}: `extra_spread` not specified, set to 0.')

        spot = self._make_spot_rates()
        n_months = (self.maturity_date - self.issue_date).n
        par_yield = convert_interest_rates(
            spot, interval_unit="M", from_kind="spot", to_kind="par", coupon_frequency=self.coupon_frequency)[n_months]
        self.coupon_rate = float(par_yield)

        return self

    def calculate_amortization_rate(self) -> Self:
        """
        Calibrate the amortization rate using the set amortized cost price.
        """
        if math.isnan(self.amortized_cost_price):
            raise ValueError('amortized_cost_price need to be set first.')
        self.amort_rate = solve_ytm(
            target_pv=self.amortized_cost_price,
            cash_flow=self._make_cash_flow(),
            freq=1 if self.coupon_frequency == 0 else self.coupon_frequency,  # 1 for zero coupon bond
            initial_guess=self.coupon_rate or 0.0
        )
        return self

    def calibrate_extra_spread(self) -> Self:
        """
        Calibrate `extra_spread` so the modeled price matches `market_price`.
        """
        if math.isnan(self.market_price):
            raise ValueError('market_price need to be set first.')
        self.extra_spread = solve_z_spread(
            target_pv=self.market_price,
            cash_flow=self._make_cash_flow(),
            spot=self._make_spot_rates(plus=0.0)
        )
        return self

    def calculate_market_price(self) -> Self:
        """
        Calculate the market price using the current spread assumptions.
        """
        pricer = self._make_pricer()
        self.market_price = pricer.calculate_market_price(self.period, spot=self._make_spot_rates())
        return self

    def risk_neutralize(self) -> Self:
        """
        Set `extra_spread` to zero and scale cash flows to match the market price.
        """
        if math.isnan(self.market_price):
            raise ValueError('market_price need to be set first.')
        self.extra_spread = 0.0
        pricer = self._make_pricer()
        calc_price = pricer.calculate_market_price(self.period, spot=self._make_spot_rates())
        scale = self.market_price / calc_price
        self.face_value *= scale  # scale face_value that makes market_price
        if self.bond_cash_flow is not None:
            self.bond_cash_flow = BondCashFlow(coupon=self.bond_cash_flow.coupon * scale,
                                               principal=self.bond_cash_flow.principal * scale)
        return self

    def calibrate_prob_of_default(self, credit_spread: float) -> Self:
        """
        Creates a `DefaultRiskParams` object for the bond's `default_risk`, and calibrate probability of default
        to be consistent with the credit spread. Not affects decrement or recovery.

        The `DefaultRiskParams` are set up using follows parameters:
            marginal_prob_of_default (MPD): calibrate it to be consistent with `credit_spread`
            (not used) pd_affects_decrement: False => no decrement
            (not used) loss_given_default (LGD): 1.0 => makes recovery cash flow to be 0.0

        Args:
            credit_spread: component that compensates credit risk
        """
        if isinstance(self.default_risk, DefaultRisk):
            raise ValueError(f"'{self.default_risk.default_risk_id}': 'DefaultRisk' object is not allowed to manually set parameters.")
        if math.isnan(self.market_price):
            raise ValueError('market_price need to be set first.')
        pricer = self._make_pricer()
        comprehensive_spread = solve_z_spread(target_pv=self.market_price, cash_flow=self._make_cash_flow(),
                                              spot=self._make_spot_rates(plus=0.0))
        net_spread = comprehensive_spread - credit_spread
        pv_cf = pricer.calculate_market_price(valn_date=self.period,
                                              spot=self._make_spot_rates(plus=net_spread))
        mpd = 1 - self.market_price / pv_cf  # makes (1 - mpd) * `pv_cf` @ `disc w/o credit` = mv
        self.default_risk = DefaultRiskParams(default_risk_id=self.asset_id, marginal_prob_of_default=mpd,
                                              loss_given_default=1.0, pd_affects_decrement=False)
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
            raise TypeError(f"Invalid type of pipeline {type(pipeline)}, expected 'list' or 'str'")

        for step in pipeline:
            if isinstance(step, str):
                name, kwargs = step.lower(), {}
            elif isinstance(step, tuple):
                name, kwargs = step[0].lower(), step[1]
            else:
                raise TypeError(f"Invalid type of pipeline {type(step)}, expected 'str' or 'dict'")
            if name in ('calibrate_extra_spread', 'calculate_extra_spread', 'extra_spread'):
                self.calibrate_extra_spread()
            elif name in ('calculate_market_price', 'market_price'):
                self.calculate_market_price()
            elif name in ('calculate_amortization_rate', 'amortization_rate', 'calculate_amort_rate', 'amort_rate'):
                self.calculate_amortization_rate()
            elif name in ('derive_coupon_rate', 'calculate_coupon_rate', 'coupon_rate'):
                self.derive_coupon_rate()
            elif name in ('risk_neutralization', 'risk_neutralize'):
                self.risk_neutralize()
            elif name in ('calibrate_prob_of_default', 'prob_of_default'):
                self.calibrate_prob_of_default(**kwargs)
            else:
                warnings.warn(f"{type(self).__name__}: '{name}' is ignored as no method matches.")

        # Validate required data
        if math.isnan(self.coupon_rate): raise ValueError("coupon_rate is not yet set.")
        if math.isnan(self.market_price): raise ValueError("market_price is not yet set.")
        if math.isnan(self.amortized_cost_price): raise ValueError("amortized_cost_price is not yet set.")
        if math.isnan(self.extra_spread): self.calibrate_extra_spread()
        if math.isnan(self.amort_rate): self.calculate_amortization_rate()

        # Validate initial price
        if self.is_profile and not math.isclose(self.amortized_cost_price, self.market_price, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f'Bond {self.asset_id} at {self.period}: amortized_cost_price != market_price at purchase, '
                             f'amortized_cost_price={self.amortized_cost_price}, market_price={self.market_price}')

        # Validate timing constraints
        if not self.is_profile and self.issue_date > self.period:
            raise ValueError(f"Issue date of existing bond should not be later than {self.period}.")
        if self.is_profile and self.issue_date != self.period:
            raise ValueError(f"New bond must be initialized at purchase {self.issue_date}.")

        # Create the bond
        return Bond(
            model_engine=self.model_engine,
            asset_id=self.asset_id,
            attr_aliases=self.attr_aliases,
            currency=self.currency,
            qty=self.qty,
            issue_date=self.issue_date,
            maturity_date=self.maturity_date,
            coupon_rate=self.coupon_rate,
            coupon_frequency=self.coupon_frequency,
            face_value=self.face_value,
            bond_cash_flow=self.bond_cash_flow,
            market_price=self.market_price,
            extra_spread=self.extra_spread,
            amortized_cost_price=self.amortized_cost_price,
            amortization_rate=self.amort_rate,
            yield_curve=self.yield_curve,
            default_risk=self.default_risk,
            is_profile=self.is_profile,
            entry_date=self.entry_date,
            **self.extra_kwargs
        )