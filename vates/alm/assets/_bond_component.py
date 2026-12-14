from functools import cached_property
import math
import numpy as np
import pandas as pd
import numpy.typing as npt
import warnings
from dataclasses import dataclass, field
from typing import Self, Literal

from vates.finmath import convert_interest_rates, solve_ytm, solve_z_spread


@dataclass(frozen=True)
class BondParameters:
    """
    Data class to hold bond parameters.

    Attributes:
        issue_date (pd.Period): Issue date of the bond.
        maturity_date (pd.Period): Maturity date of the bond.
        coupon_rate (float): Coupon rate (decimal), e.g., 0.035 for 3.5%.
        coupon_frequency (int): Coupon frequency per year; possible values:
            0: at maturity / zero coupon (one-off payment)
            1: annual
            2: semi-annual
            4: quarterly
            12: monthly
        face_value (float): Face value of the bond.
        issue_price (float): Issue price of the bond.
    """
    issue_date: pd.Period
    maturity_date: pd.Period
    coupon_rate: float
    coupon_frequency: int
    face_value: float
    issue_price: float = float("nan")

    def __post_init__(self):
        if self.issue_date >= self.maturity_date:
            raise ValueError(f'issue_date {self.issue_date} >= maturity_date {self.maturity_date}.')
        if self.face_value <= 0:
            raise ValueError(f'face_value={self.face_value}, expected positive.')
        if self.coupon_frequency not in (0, 1, 2, 4, 12):
            raise ValueError(f'Invalid coupon_freq={self.coupon_frequency}, expected [0, 1, 2, 4, 12].')
        if self.coupon_interval != 0 and self.lifespan_in_months % self.coupon_interval != 0:
            warnings.warn(
                f"Months between maturity date ({self.maturity_date}) and issue date ({self.issue_date}) is not "
                f"divisible by coupon interval ({self.coupon_interval}). Maturity date will be used in "
                f"determining months to pay coupon.")
        if not 0 <= self.coupon_rate < 0.2:
            warnings.warn(f'coupon_rate={self.coupon_rate} not in normal range [0%, 20%), suggest to check.')
        elif self.coupon_rate == 0:
            if math.isnan(self.issue_price):
                warnings.warn(f"Zero coupon bond: 'issue_price' is not provided, accrued interest is not available.")
            elif self.issue_price > self.face_value:
                warnings.warn(f"Zero coupon bond: issue price ({self.issue_price:.4f}) > face value ({self.face_value:.4f}).")

    @cached_property
    def issue_ym(self) -> pd.Period:
        return pd.Period(self.issue_date, freq="M")

    @cached_property
    def maturity_ym(self) -> pd.Period:
        return pd.Period(self.maturity_date, freq="M")

    @cached_property
    def coupon_interval(self) -> int:
        return (12 // self.coupon_frequency) if (self.coupon_frequency != 0) else 0

    @cached_property
    def lifespan_in_months(self) -> int:
        return (self.maturity_ym - self.issue_ym).n


@dataclass(frozen=True, slots=True)
class BondCashFlow:
    """
    Data class to hold bond cash flow.

    Attributes:
        coupon (np.ndarray): Coupon cash flows of the bond
        principal (np.ndarray): Principal cash flows of the bond
        accrued_interest (np.ndarray): Accrued interest (ex-coupon) of the bond
    """
    coupon: npt.NDArray[np.float64]
    principal: npt.NDArray[np.float64]
    accrued_interest: npt.NDArray[np.float64] = field(default_factory=lambda: np.empty(0))

    def __post_init__(self):
        if len(self.coupon) != len(self.principal):
            raise ValueError(f"len(coupon): {len(self.coupon)} != len(principal): {len(self.coupon)}")
        if len(self.accrued_interest) == 0:
            warnings.warn(f"`accrued_interest` is not provided.")
        elif len(self.accrued_interest) != len(self.principal):
            warnings.warn(f"len(accrued_interest): {len(self.coupon)} != len(principal): {len(self.coupon)}")

    @classmethod
    def from_params(cls, params: BondParameters) -> Self:
        """
        Create BondCashFlow from BondParameters.

        Args:
            params (BondParameters): Bond parameters

        Returns:
            BondCashFlow: Bond cash flow (coupon and principal), if used by `BondCashFlowGenerator`, array
                index `0, 1, ..., n-1` must correspond to month `1, 2, ..., n`
        """
        n_months = params.lifespan_in_months
        face_value = params.face_value
        coupon_rate = params.coupon_rate
        coupon_freq = params.coupon_frequency
        principal = np.zeros(n_months)
        principal[-1] = face_value
        coupon = np.zeros(n_months)
        accrued_interest = np.zeros(n_months)
        if coupon_rate == 0.0:  # zero coupon bond
            accrued_interest[:-1] = np.arange(1, n_months) / n_months * (face_value - params.issue_price)
        elif coupon_freq == 0:  # one-off payment at maturity
            coupon[-1] = face_value * coupon_rate
            accrued_interest[:-1] = np.arange(1, n_months) / n_months * coupon[-1]
        else:  # i.e. coupon_freq in (1, 2, 4, 12)
            amount = face_value * coupon_rate / coupon_freq
            interval = 12 // coupon_freq
            coupon[::-interval] = amount  # traverse the array backward
            offset = n_months % interval
            factor = np.arange(1 - offset, n_months - offset) % interval
            accrued_interest[:-1] = factor / interval * amount
        return cls(coupon=coupon, principal=principal, accrued_interest=accrued_interest)

    @property
    def total(self) -> npt.NDArray[np.float64]:
        return self.coupon + self.principal


class BondCashFlowGenerator:
    """
    Handles cash flow generation for bonds.

    Attributes:
        params (BondParameters): Bond parameters.
        _bond_cash_flow (np.ndarray): Bond cash flows since issue, array index `0, 1, ..., n-1` corresponds to
            month `1, 2, ..., n`
        _total_cash_flow (np.ndarray): Bond total cash flow since issue, array index `0, 1, ..., n-1` corresponds to
            month `1, 2, ..., n`
    """

    __slots__ = ('params', '_bond_cash_flow', '_total_cash_flow',)

    def __init__(self, bond_params: BondParameters, bond_cash_flow: BondCashFlow | None = None):
        """
        Initialize the cash flow generator.

        Args:
            bond_params (BondParameters): Parameters of the bond.
            bond_cash_flow (BondCashFlow): Cash flows since issue; derived from `bond_params`
                if not provided (`None`); defaults to `None`.
        """
        self.params: BondParameters = bond_params
        self._bond_cash_flow: BondCashFlow = bond_cash_flow or BondCashFlow.from_params(self.params)
        self._total_cash_flow: npt.NDArray[np.float64] = self._bond_cash_flow.total
        if (n1 := len(self._total_cash_flow)) != (n2 := self.params.lifespan_in_months):
            raise ValueError(f"len(cash_flow): {n1} != (maturity_date - issue_date): {n2}.")

    @property
    def bond_cash_flow(self) -> BondCashFlow:
        return self._bond_cash_flow

    def get_coupon(self, ref_date: pd.Period) -> float:
        """
        Get the coupon payment at a specific month.

        Args:
            ref_date (pd.Period): The date for which to calculate coupon.

        Returns:
            float: Coupon payment for the month.
        """
        age_in_month = (ref_date - self.params.issue_ym).n
        if 0 < age_in_month <= self.params.lifespan_in_months:
            return float(self._bond_cash_flow.coupon[age_in_month - 1])
        return 0.0

    def get_principal(self, ref_date: pd.Period) -> float:
        """
        Get the principal payment at a specific month.

        Args:
            ref_date (pd.Period): The date for which to calculate principal.

        Returns:
            float: Principal payment for the month.
        """
        age_in_month = (ref_date - self.params.issue_ym).n
        if 0 < age_in_month <= self.params.lifespan_in_months:
            return float(self._bond_cash_flow.principal[age_in_month - 1])
        return 0.0

    def get_accrued_interest(self, ref_date: pd.Period, day_adj: float | None = None) -> float:
        """
        Get the accrued interest (ex-coupon) as at end of a specific month.

        Args:
            ref_date (pd.Period): The date for which to calculate coupon.
            day_adj (float): A number between 0 and 1 to take into account the day adjustment for coupon interest
                accrual at month end; 0 and 1 means that coupon day is at the beginning and end of month, respectively.
                If omitted (None), will use `params.maturity.day / ref_date.days_in_month`.
        Returns:
            float: Accrued interest (ex-coupon) as at end of the month.

        Raises:
            ValueError: If `day_adj` is not between 0 and 1.
        """
        age_in_month = (ref_date - self.params.issue_ym).n
        if not (0 < age_in_month < self.params.lifespan_in_months):
            return 0.0
        if day_adj is None:
            day_adj = min(self.params.maturity_date.day / ref_date.days_in_month, 1)
        elif not (0 <= day_adj <= 1):
            raise ValueError(f"day_adj: {day_adj} is not between 0 and 1.")
        aci0 = self._bond_cash_flow.accrued_interest[age_in_month - 1]
        if math.isclose(day_adj, 1):
            return aci0
        aci1 = self._bond_cash_flow.accrued_interest[age_in_month]
        return aci0 * day_adj + aci1 * (1 - day_adj)

    def get_future_cash_flow(self, ref_date: pd.Period) -> npt.NDArray[np.float64]:
        """
        Get cash flows from a specific date forward.

        Args:
            ref_date (pd.Period): The specific date (t).

        Returns:
            npt.NDArray[np.float64]: Array of future cash flows (t+1, t+2, ...), `np.zeros(0)` for matured or not yet issued.
        """
        age_in_month = (ref_date - self.params.issue_ym).n
        if 0 <= age_in_month < self.params.lifespan_in_months:
            return self._total_cash_flow[age_in_month:]
        return np.zeros(0)


class BondAmortizer:
    """
    Handles bond amortization.
    """

    __slots__ = ('_cash_flow_gen', '_params', '_effective_annual_rate', '_prices', '_interests',)

    def __init__(self, cash_flow_generator: BondCashFlowGenerator):
        """
        Initialize the bond pricer.

        Args:
            cash_flow_generator (BondCashFlowGenerator): Cash flow generator.
        """
        self._cash_flow_gen: BondCashFlowGenerator = cash_flow_generator
        self._params: BondParameters = cash_flow_generator.params
        self._effective_annual_rate: float = float("nan")
        self._prices: np.ndarray = np.zeros(0)
        self._interests: np.ndarray = np.zeros(0)

    def amortize(self, start_date: pd.Period, start_price: float) -> None:
        cash_flow = self._cash_flow_gen.get_future_cash_flow(start_date)
        amort_rate = solve_ytm(target_pv=start_price, cash_flow=cash_flow, freq=1, initial_guess=self._params.coupon_rate)
        n = (start_date - self._params.issue_ym).n
        n_months = self._params.lifespan_in_months
        prices = np.full(n_months + 1, fill_value=np.nan)
        interests = np.full(n_months + 1, fill_value=np.nan)
        prices[n] = start_price
        factor = (1 + amort_rate) ** (1 / 12)
        for i, cf in enumerate(cash_flow, n + 1):
            prices[i] = prices[i-1] * factor - cf
        interests[1:] = prices[:-1] * (factor - 1)
        self._effective_annual_rate = amort_rate
        self._prices = prices
        self._interests = interests

    def get_price(self, ref_date: pd.Period) -> float:
        age_in_month = (ref_date - self._params.issue_ym).n
        if 0 <= age_in_month <= self._params.lifespan_in_months:
            return self._prices[age_in_month] if (self._prices is not None) else float('nan')
        return 0.0

    def get_interest(self, ref_date: pd.Period) -> float:
        age_in_month = (ref_date - self._params.issue_ym).n
        if 0 <= age_in_month <= self._params.lifespan_in_months:
            return self._interests[age_in_month] if (self._interests is not None) else float('nan')
        return 0.0

    def get_amortization_rate(self, kind: Literal["nominal", "effective"]) -> float:
        freq = self._params.coupon_frequency
        if kind == "effective" or freq == 1 or freq == 0:
            return self._effective_annual_rate
        return ((1 + self._effective_annual_rate) ** (1 / freq) - 1) * freq


@dataclass(slots=True, frozen=True)
class BondRiskMetrics:
    yield_to_maturity: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    effective_duration: float


class BondPricer:
    """
    Handles bond pricing calculations.

    Attributes:
        _cash_flow_gen (BondCashFlowGenerator): Cash flow generator.
    """

    __slots__ = ('_cash_flow_gen',)

    def __init__(self, cash_flow_generator: BondCashFlowGenerator):
        """
        Initialize the bond pricer.

        Args:
            cash_flow_generator (BondCashFlowGenerator): Cash flow generator.
        """
        self._cash_flow_gen: BondCashFlowGenerator = cash_flow_generator

    def calculate_price(self, valn_date: pd.Period, *, discount_rate: npt.NDArray[np.float64],
                        discount_rate_kind: Literal["discount", "spot"]) -> float:
        """
        Calculate market price using risk-adjusted spot rates.

        Args:
            valn_date (pd.Period): Valuation date.
            discount_rate (npt.NDArray[np.float64]): Discount rate.
            discount_rate_kind (Literal["discount", "spot"]): Discount rate kind.

        Returns:
            float: Market price.

        Raises:
            ValueError: Invalid `curve_kind`.
        """
        cash_flow = self._cash_flow_gen.get_future_cash_flow(valn_date)
        n = len(cash_flow)
        if n == 0:  # matured
            return 0.0
        if discount_rate_kind == "discount":
            discount = discount_rate
        elif discount_rate_kind == "spot":
            discount = convert_interest_rates(discount_rate, interval_unit="M", from_kind="spot", to_kind="discount")
        else:
            raise ValueError(f"Invalid curve kind: {discount_rate_kind}, expected ('discount', 'spot')")
        return np.dot(cash_flow, discount[1:n + 1])

    def solve_z_spread(self, valn_date: pd.Period, *, price: float, spot: npt.NDArray[np.float64]) -> float:
        """Solve z-spread for the bond

        Args:
            valn_date (pd.Period): Valuation date.
            price (float): Market price of the bond.
            spot (npt.NDArray[np.float64]): Spot rates.

        Returns:
            float: z-spread of the bond.
        """
        cash_flow = self._cash_flow_gen.get_future_cash_flow(valn_date)
        return solve_z_spread(target_pv=price, cash_flow=cash_flow, spot=spot)

    def calculate_risk_metrics(self, *, valn_date: pd.Period, price: float, spot: npt.NDArray[np.float64],
                               eff_dur_delta: float) -> BondRiskMetrics:
        """
        Calculate all risk metrics for the bond.

        Args:
            valn_date (pd.Period): Valuation date.
            price (float): Market price of the bond.
            spot (npt.NDArray[np.float64]): Spot rates for effective duration calculation.
            eff_dur_delta (float): Delta yield curve for effective duration calculation.

        Returns:
            BondRiskMetrics: BondRiskMetrics object.

        """
        ytm = self.calculate_yield_to_maturity(valn_date=valn_date, price=price)
        mac_dur, mod_dur, conv = self.calculate_duration_convexity(valn_date=valn_date, ytm=ytm)
        eff_dur = self.calculate_effective_duration(valn_date=valn_date, spot=spot, delta=eff_dur_delta)
        return BondRiskMetrics(yield_to_maturity=ytm, macaulay_duration=mac_dur, modified_duration=mod_dur,
                               convexity=conv, effective_duration=eff_dur)

    def calculate_yield_to_maturity(self, *, valn_date: pd.Period, price: float) -> float:
        """
        Calculate yield to maturity.

        Args:
            valn_date (pd.Period): Valuation date.
            price (float): Market price of the bond.

        Returns:
            float: Yield to maturity.
        """
        freq = self._cash_flow_gen.params.coupon_frequency
        freq = 1 if freq == 0 else freq  # 1 for zero coupon bond
        cash_flow = self._cash_flow_gen.get_future_cash_flow(valn_date)
        if len(cash_flow) == 0:  # matured
            return 0.0
        return solve_ytm(target_pv=price, cash_flow=cash_flow, freq=freq, initial_guess=0.0)

    def calculate_duration_convexity(self, *, valn_date: pd.Period, ytm: float) -> tuple[float, float, float]:
        """
        Calculate Macaulay Duration, Modified Duration and Convexity

        Args:
            valn_date (pd.Period): Valuation date.
            ytm (float): Yield to maturity.

        Returns:
            tuple[float, float, float]: (mac_duration, mod_duration, convexity).
        """
        cash_flow = self._cash_flow_gen.get_future_cash_flow(valn_date)
        if len(cash_flow) == 0:  # matured
            return 0.0, 0.0, 0.0

        freq = self._cash_flow_gen.params.coupon_frequency
        freq = 1 if freq == 0 else freq  # 1 for zero coupon bond
        disc_fac = (1 / (1 + ytm / freq)) ** (1 / 12 * freq)  # monthly discount factor

        present_value = 0.0
        weighted_time = 0.0
        convexity_sum = 0.0

        for i, cf in enumerate(cash_flow, 1):
            if abs(cf) < 1e-10:
                continue
            t = i / 12  # t in years
            pv_cf = cf * disc_fac ** i
            present_value += pv_cf
            weighted_time += t * pv_cf
            convexity_sum += pv_cf * t * (t + 1 / freq)

        mac_duration = weighted_time / present_value
        mod_duration = mac_duration / (1 + ytm / freq)

        convexity_denominator = present_value * (1 + ytm / freq) ** 2
        convexity = convexity_sum / convexity_denominator

        return mac_duration, mod_duration, convexity

    def calculate_effective_duration(self, *, valn_date: pd.Period, spot: npt.NDArray[np.float64],delta: float) -> float:
        """
        Calculate effective duration

        Args:
            valn_date (pd.Period): Valuation date.
            spot (npt.NDArray[np.float64]): Spot rates.
            delta (float): Delta yield curve for effective duration calculation.

        Returns:
            float: Effective duration
        """
        pv_ = self.calculate_price(valn_date, discount_rate=spot, discount_rate_kind="spot")
        pvu = self.calculate_price(valn_date, discount_rate=spot + delta, discount_rate_kind="spot")
        pvd = self.calculate_price(valn_date, discount_rate=spot - delta, discount_rate_kind="spot")
        return (pvd - pvu) / (2 * delta * pv_)
