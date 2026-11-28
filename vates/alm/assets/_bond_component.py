import math
import numpy as np
import pandas as pd
import numpy.typing as npt
import warnings
from dataclasses import dataclass
from typing import Self

from vates.finmath import convert_interest_rates, solve_ytm


@dataclass(frozen=True, slots=True)
class BondParameters:
    """
    Data class to hold bond parameters.

    Attributes:
        issue_date (pd.Period): Issue date of the bond.
        maturity_date (pd.Period): Maturity date of the bond.
        coupon_rate (float): Coupon rate.
        coupon_freq (int): Coupon frequency per year; possible values:
            0: one-off payment at maturity
            1: annually
            2: half-yearly
            4: quarterly
            12: monthly
        face_value (float): Face value of the bond.
    """
    issue_date: pd.Period
    maturity_date: pd.Period
    coupon_rate: float
    coupon_freq: int
    face_value: float

    def __post_init__(self):
        if self.issue_date >= self.maturity_date:
            raise ValueError(f'issue_date {self.issue_date} >= maturity_date {self.maturity_date}.')
        if self.face_value <= 0:
            raise ValueError(f'face_value={self.face_value}, expected positive.')
        if self.coupon_freq not in (0, 1, 2, 4, 12):
            raise ValueError(f'Invalid coupon_freq={self.coupon_freq}, expected [0, 1, 2, 4, 12].')
        if self.coupon_interval and self.lifespan_in_months % self.coupon_interval != 0:
            warnings.warn(
                f"Months between maturity date ({self.maturity_date}) and issue date ({self.issue_date}) is not "
                f"divisible by coupon interval ({self.coupon_interval}). Maturity date will be used in "
                f"determining months to pay coupon.")
        if not -0.05 < self.coupon_rate < 0.2:
            warnings.warn(f'coupon_rate={self.coupon_rate} not in normal range, recommend to check.')

    @property
    def coupon_interval(self) -> int | None:
        if self.coupon_freq != 0:
            return 12 // self.coupon_freq
        else:
            return None

    @property
    def lifespan_in_months(self) -> int:
        return (self.maturity_date - self.issue_date).n


@dataclass(frozen=True, slots=True)
class BondCashFlow:
    """
    Data class to hold bond cash flow.

    Attributes:
        coupon (np.ndarray): Coupon cash flows of the bond
        principal (np.ndarray): Principal cash flows of the bond
    """
    coupon: npt.NDArray[np.float64]
    principal: npt.NDArray[np.float64]

    def __post_init__(self):
        if len(self.coupon) != len(self.principal):
            raise ValueError(f"len(coupon): {len(self.coupon)} != len(principal): {len(self.coupon)}")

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
        coupon_freq = params.coupon_freq
        principal = np.zeros(n_months)
        principal[-1] = face_value
        coupon = np.zeros(n_months)
        if coupon_rate == 0.0:  # zero coupon bond
            pass
        elif coupon_freq == 0:  # one-off payment at maturity
            coupon[-1] = face_value * coupon_rate
        else:  # i.e. coupon_freq in (1, 2, 4, 12)
            amount = face_value * coupon_rate / coupon_freq
            interval = 12 // coupon_freq
            coupon[::-interval] = amount  # traverse the array backward
        return cls(coupon=coupon, principal=principal)

    @property
    def total(self) -> npt.NDArray[np.float64]:
        return self.coupon + self.principal

    def __mul__(self, other: float) -> 'BondCashFlow':
        return BondCashFlow(coupon=self.coupon * other, principal=self.principal * other)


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
        age_in_month = (ref_date - self.params.issue_date).n
        if 0 < age_in_month <= self.params.lifespan_in_months:
            return float(self._bond_cash_flow.coupon[age_in_month - 1])
        return 0.0

    def get_principal(self, ref_date: pd.Period) -> float:
        """
        Get the principal payment at a specific month.

        Args:
            ref_date (pd.Period): The date for which to calculate principal.

        Returns:
            float: Principal payment for the month (at the maturity date).
        """
        age_in_month = (ref_date - self.params.issue_date).n
        if 0 < age_in_month <= self.params.lifespan_in_months:
            return float(self._bond_cash_flow.principal[age_in_month - 1])
        return 0.0

    def get_future_cash_flow(self, ref_date: pd.Period) -> npt.NDArray[np.float64]:
        """
        Get cash flows from a specific date forward.

        Args:
            ref_date (pd.Period): The specific date (t).

        Returns:
            npt.NDArray[np.float64]: Array of future cash flows (t+1, t+2, ...), length is 0 for matured.
        """
        age_in_month = (ref_date - self.params.issue_date).n
        return self._total_cash_flow[age_in_month:]


class BondPricer:
    """
    Handles bond pricing calculations.

    Attributes:
        cash_flow_gen (BondCashFlowGenerator): Cash flow generator.
    """

    __slots__ = ('cash_flow_gen', '_amortized_prices', '_amortized_interests')

    def __init__(self, cash_flow_generator: BondCashFlowGenerator):
        """
        Initialize the bond pricer.

        Args:
            cash_flow_generator (BondCashFlowGenerator): Cash flow generator.
        """
        self.cash_flow_gen: BondCashFlowGenerator = cash_flow_generator
        self._amortized_prices: np.ndarray | None = None
        self._amortized_interests: np.ndarray | None = None

    def calculate_market_price(self, valn_date: pd.Period, *, spot: npt.NDArray[np.float64] | None = None,
                               discount: npt.NDArray[np.float64] | None = None) -> float:
        """
        Calculate market price using risk-adjusted spot rates.

        Args:
            valn_date (pd.Period): Valuation date.
            spot (npt.NDArray[np.float64]): Spot rates.
            discount (npt.NDArray[np.float64]): Discount rates.

        Returns:
            float: Market price.

        Raises:
            ValueError: Neither 'discount_factors' nor 'spot' are provided.
        """
        cash_flow = self.cash_flow_gen.get_future_cash_flow(valn_date)
        n = len(cash_flow)
        if n == 0:  # matured
            return 0.0
        if discount is not None:
            pass
        elif spot is not None:
            discount = convert_interest_rates(spot, interval_unit="M", from_kind="spot", to_kind="discount")
        else:
            raise ValueError(f"Neither 'discount_factors' nor 'spot' are provided.")
        return np.dot(cash_flow, discount[1:n + 1])

    def calculate_amortized_price(self, valn_date: pd.Period, amort_rate: float) -> float:
        """
        Calculate amortized price using amortized rate.

        Args:
            valn_date (pd.Period): Valuation date.
            amort_rate (float): Amortization rate.

        Returns:
            float: Amortized price.
        """
        cash_flow = self.cash_flow_gen.get_future_cash_flow(valn_date)
        n = len(cash_flow)
        if n == 0:  # matured
            return 0.0
        time = np.arange(1, n + 1)  # time in month
        coupon_freq = self.cash_flow_gen.params.coupon_freq
        freq = 1 if coupon_freq == 0 else coupon_freq  # 1 for zero coupon bond
        factor = (1 + amort_rate / freq) ** (-freq / 12)
        discount = factor ** time
        return np.dot(cash_flow, discount)

    def lock_amortized_price(self, amort_rate: float, start_date: pd.Period | None = None,
                             start_price: float | None = None) -> None:
        if start_date is None:
            start_date = self.cash_flow_gen.params.issue_date
            n = 0
            start_price = self.calculate_amortized_price(start_date, amort_rate)
        else:
            n = (start_date - self.cash_flow_gen.params.issue_date).n
        if start_price is None:
            raise ValueError(f"'init_price' is not provided.")
        prices = np.full(self.cash_flow_gen.params.lifespan_in_months + 1, fill_value=np.nan)
        interests = np.full(self.cash_flow_gen.params.lifespan_in_months + 1, fill_value=np.nan)
        prices[n] = start_price
        cash_flow = self.cash_flow_gen.get_future_cash_flow(start_date)
        coupon_freq = self.cash_flow_gen.params.coupon_freq
        freq = 1 if coupon_freq == 0 else coupon_freq  # 1 for zero coupon bond
        factor = (1 + amort_rate / freq) ** (freq / 12)
        factor_int = factor - 1
        for i, cf in enumerate(cash_flow, n + 1):
            prices[i] = prices[i-1] * factor - cf
            interests[i] = prices[i-1] * factor_int
        self._amortized_prices = prices
        self._amortized_interests = interests

    def get_amortized_price(self, ref_date: pd.Period) -> float:
        if self._amortized_prices is None:
            return float('nan')
        n = (ref_date - self.cash_flow_gen.params.issue_date).n
        return float(self._amortized_prices[n])

    def get_amortized_interest(self, ref_date: pd.Period) -> float:
        if self._amortized_interests is None:
            return float('nan')
        n = (ref_date - self.cash_flow_gen.params.issue_date).n
        return float(self._amortized_interests[n])


class BondRiskCalculator:
    """
    Handles risk metric calculations (duration, convexity, etc.).

    Attributes:
        _pricer (BondPricer): Bond pricer.
    """
    __slots__ = ('_pricer',)

    def __init__(self, pricer: BondPricer):
        """
        Initialize the risk calculator.

        Args:
            pricer (BondPricer): Bond pricer.
        """
        self._pricer = pricer

    def calculate_all_risk_metrics(self, *, valn_date: pd.Period, market_price: float,
                                   spot: npt.NDArray[np.float64], eff_dur_delta: float = 0.001):
        """
        Calculate all risk metrics for the bond.

        Args:
            valn_date (pd.Period): Valuation date.
            market_price (float): Market price of the bond.
            spot (npt.NDArray[np.float64]): Spot rates for effective duration calculation.
            eff_dur_delta (float): Delta yiled curve for effective duration calculation.
        """
        ytm = self.calculate_yield_to_maturity(valn_date=valn_date, market_price=market_price)
        mac_dur, mod_dur, conv = self.calculate_duration_convexity(valn_date=valn_date, ytm=ytm,
                                                                   market_price=market_price)
        eff_dur = self.calculate_effective_duration(valn_date=valn_date, spot=spot, market_price=market_price,
                                                    delta=eff_dur_delta)

        return {
            "yield_to_maturity": ytm,
            "macaulay_duration": mac_dur,
            "modified_duration": mod_dur,
            "convexity": conv,
            "effective_duration": eff_dur,
        }

    def calculate_yield_to_maturity(self, *, valn_date: pd.Period, market_price: float) -> float:
        """
        Calculate yield to maturity.

        Args:
            valn_date (pd.Period): Valuation date.
            market_price (float): Market price of the bond.

        Returns:
            float: Yield to maturity.
        """
        coupon_freq = self._pricer.cash_flow_gen.params.coupon_freq
        freq = 1 if coupon_freq == 0 else coupon_freq  # 1 for zero coupon bond
        cash_flow = self._pricer.cash_flow_gen.get_future_cash_flow(valn_date)
        if len(cash_flow) == 0:  # matured
            return 0.0
        return solve_ytm(target_pv=market_price, cash_flow=cash_flow, freq=freq, initial_guess=0.0)

    def calculate_duration_convexity(self, *, valn_date: pd.Period, ytm: float, market_price: float | None = None
                                     ) -> tuple[float, float, float]:
        """
        Calculate Macaulay Duration, Modified Duration and Convexity

        Args:
            valn_date (pd.Period): Valuation date.
            ytm (float): Yield to maturity.
            market_price (float|None): Market price for validation, if None skipped.

        Returns:
            tuple[float, float, float]: (mac_duration, mod_duration, convexity).
        """
        cash_flow = self._pricer.cash_flow_gen.get_future_cash_flow(valn_date)
        if len(cash_flow) == 0:  # matured
            return 0.0, 0.0, 0.0

        coupon_freq = self._pricer.cash_flow_gen.params.coupon_freq
        freq = 1 if coupon_freq == 0 else coupon_freq  # 1 for zero coupon bond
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

        if market_price and math.isclose(present_value, market_price, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f'Present value {present_value: .4f} != market price {market_price: .4f}')

        mac_duration = weighted_time / present_value
        mod_duration = mac_duration / (1 + ytm / freq)

        convexity_denominator = present_value * (1 + ytm / freq) ** 2
        convexity = convexity_sum / convexity_denominator

        return mac_duration, mod_duration, convexity

    def calculate_effective_duration(self, *, valn_date: pd.Period, spot: npt.NDArray[np.float64],
                                     market_price: float | None = None, delta: float = 0.001) -> float:
        """
        Calculate effective duration

        Args:
            valn_date (pd.Period): Valuation date.
            spot (npt.NDArray[np.float64]): Spot rates.
            market_price (float|None): Market price for validation, if None skipped.
            delta (float): Delta yiled curve for effective duration calculation.

        Returns:
            float: Effective duration
        """
        pv0 = self._pricer.calculate_market_price(valn_date, spot=spot)
        if market_price and math.isclose(pv0, market_price, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f'Present value {pv0: .4f} != market price {market_price: .4f}')
        pvu = self._pricer.calculate_market_price(valn_date, spot=spot + delta)
        pvd = self._pricer.calculate_market_price(valn_date, spot=spot - delta)
        return (pvd - pvu) / (2 * delta * pv0)
