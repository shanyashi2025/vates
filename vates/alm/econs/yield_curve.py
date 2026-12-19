import numpy as np
import numpy.typing as npt
import pandas as pd
from collections.abc import Mapping, Iterable
from typing import Literal

from vates._core import ProjModelEngine, time_synchronized, TDimArrayVariable, make_proj_variable
from vates.finmath import InterestRateTermStructure
from vates.utils import TimeMarker, time_guard


class YieldCurveTrajectory:
    __slots__ = ('spot', '_terms')
    _FIELDS = frozenset({'spot_rate',})
    _TERMS: tuple[int, ...] = tuple((*range(12, 61, 12), *range(120, 601, 120)))  # default: 1/2/3/4/5/10/20/30/40/50Y

    def __init__(self, *, model_engine: ProjModelEngine | None, owner: str, tag: str,
                 name_terms: Mapping[str, tuple[str, Iterable[int]]] | None):
        name_terms = dict(name_terms or {})
        resolved_name_terms = {field: (name_terms.get(field, (field, self._TERMS))) for field in self._FIELDS}
        def _make(field: str) -> tuple[TDimArrayVariable, Iterable[int]]:
            name, terms = resolved_name_terms[field]
            return make_proj_variable(name, model_engine=model_engine, owner=owner, tag=tag, dims=[terms]), terms
        self.spot, self._terms = _make("spot_rate")

    def update(self, t: int, spot: npt.NDArray[np.float64]) -> None:
        n = len(spot)
        self.spot[t] = np.array([0.0 if i >= n else spot[i] for i in self._terms])


@time_synchronized("model_engine")
class YieldCurve:
    """
    Represents a yield curve and its derived rates.

    Attributes:
        curve_id (str): Yield curve identifier.
        _curve (InterestRateTermStructure): Yield curve (interest rate term structure)
    """
    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`
    _curve: InterestRateTermStructure

    __slots__ = ('__dict__', '__weakref__', 'time', 'period', '_time_marker', 'curve_id', '_curve', '_trajectory', )

    def __init__(
        self,
        curve_id: str,
        *,
        model_engine: ProjModelEngine | None = None,
        output_variable_tag: str = "yield_curve",
        output_variable_name_terms_overrides: Mapping[str, tuple[str, Iterable[int]]] | None = None,
    ) -> None:
        """
        Initialize a YieldCurve object.

        Args:
            curve_id (str): Unique identifier for this yield curve.
            output_variable_tag (str): Tag applied to variables in projection output.
            output_variable_name_terms_overrides (Mapping[str, tuple[str, Iterable[int]]] | None): Maps trajectory
                fields to output names and terms.
        """
        self.curve_id: str = curve_id
        self._curve: InterestRateTermStructure = InterestRateTermStructure.empty(1)
        self._trajectory: YieldCurveTrajectory = YieldCurveTrajectory(
            model_engine=model_engine, owner=curve_id, tag=output_variable_tag,
            name_terms=output_variable_name_terms_overrides)
        self._time_marker: TimeMarker = TimeMarker(initial_time=self.time or 0)

    @time_guard("_time_marker", mark=True)
    def update(self, *,
               kind: Literal["spot", "spotac", "zeroac", "forward", "forwardac", "discount"] | None = None,
               value: npt.NDArray[np.float64] | None = None) -> None:
        """
        Update the yield curve for the current time step.

        Args:
            kind (Literal["spot", "spotac", "zeroac", "forward", "forwardac", "discount"]): Update from.
            value (npt.NDArray[np.float64]): Updated value; if None, the previous value is retained.
        """
        if value is not None:
            if kind in ("spot", "spotac", "zeroac"):
                self._curve = InterestRateTermStructure.from_zeroac(value, interval_unit="M")
            elif kind in ("forward", "forwardac"):
                self._curve = InterestRateTermStructure.from_forwardac(value, interval_unit="M")
            elif kind in ("discount",):
                self._curve = InterestRateTermStructure.from_discount(value, interval_unit="M")
            else:
                raise ValueError(f"Invalid {kind=}, expected: ('spot', 'forward', 'discount').")
        self._trajectory.update(t=self.time, spot=self._curve.spot)

    @property
    @time_guard("_time_marker", require_offset=0)
    def spot(self) -> npt.NDArray[np.float64]:
        """npt.NDArray[np.float64]: Spot curve, or None if the curve has not been initialized."""
        return self._curve.spot

    @property
    @time_guard("_time_marker", require_offset=0)
    def discount(self) -> npt.NDArray[np.float64]:
        """npt.NDArray[np.float64]: Discount factors, or None if the curve has not been initialized."""
        return self._curve.discount

    @property
    @time_guard("_time_marker", require_offset=0)
    def forward(self) -> npt.NDArray[np.float64]:
        """npt.NDArray[np.float64]: Forward curve, or None if the curve has not been initialized."""
        return self._curve.forward

    @property
    @time_guard("_time_marker", require_offset=0)
    def par(self) -> dict[int, npt.NDArray[np.float64]]:
        """dict[int, npt.NDArray[np.float64]]: Par curve, or None if the curve has not been initialized."""
        return self._curve.par

    def __str__(self) -> str:
        return f"{type(self).__name__} - '{self.curve_id}'"

    @property
    def trajectory(self) -> YieldCurveTrajectory:
        """YieldCurveTrajectory: Trajectory of the yield curve."""
        return self._trajectory
