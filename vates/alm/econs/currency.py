import pandas as pd
from collections.abc import Mapping

from vates._core import ProjModelEngine, time_synchronized, make_proj_variable, TDimVariable
from vates.utils import TimeMarker, time_guard


class CurrencyTrajectory:
    __slots__ = ('fx_rate',)
    _FIELDS = frozenset({'fx_rate',})

    def __init__(self, *, model_engine: ProjModelEngine | None, owner: str, tag: str, names: Mapping[str, str] | None):
        names = dict(names or {})
        resolved_names = {field: names.get(field, field) for field in self._FIELDS}
        def _make(field: str) -> TDimVariable:
            return make_proj_variable(resolved_names[field], model_engine=model_engine, owner=owner, tag=tag)
        self.fx_rate: TDimVariable = _make("fx_rate")


@time_synchronized("model_engine")
class Currency:
    """
    Represents a currency and its FX rate time series.

    Attributes:
        currency_id (str): Currency identifier.
    """
    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`

    __slots__ = ('__dict__', '__weakref__', 'time', 'period', "_time_marker",
                 'currency_id', '_fx_rate', '_appreciate', '_trajectory', )

    def __init__(
        self,
        currency_id: str,
        *,
        model_engine: ProjModelEngine | None = None,
        fx_rate: float = float("nan"),
        output_variable_tag: str = "currency",
        output_variable_name_overrides: Mapping[str, str] | None = None,
    ) -> None:
        """
        Initialize a Currency object.

        Args:
            currency_id (str): Currency identifier.
            fx_rate (float): FX rate.
            output_variable_tag (str): Tag applied to variables in projection output.
            output_variable_name_overrides (Mapping[str, str] | None): Maps trajectory fields to output names.
        """
        self.currency_id: str = currency_id
        self._fx_rate: float = fx_rate
        self._appreciate: float = 0
        self._trajectory: CurrencyTrajectory = CurrencyTrajectory(
            model_engine=model_engine, owner=currency_id, tag=output_variable_tag, names=output_variable_name_overrides)
        self._time_marker: TimeMarker = TimeMarker(initial_time=self.time or 0)

    @property
    @time_guard("_time_marker", require_offset=0)
    def fx_rate(self) -> float:
        """float: Current FX rate"""
        return self._fx_rate

    @property
    def fx_rate_prev(self) -> float:
        """float: Previous FX rate"""
        return self._trajectory.fx_rate[self.time - 1] if self.time > 0 else float("nan")

    @property
    @time_guard("_time_marker", require_offset=0)
    def appreciate(self) -> float:
        """float: Currency appreciation over the period"""
        return self._appreciate

    @time_guard("_time_marker", mark=True)
    def update(self, *, fx_rate: float | None = None) -> None:
        """
        Update the FX rate for the current time step.

        Args:
            fx_rate (float | None): FX rate; if None, the previous value is retained.
        """
        if fx_rate is not None:
            self._fx_rate = fx_rate
        self._appreciate = self._fx_rate / self.fx_rate_prev - 1
        self._trajectory.fx_rate[self.time] = fx_rate

    def __str__(self) -> str:
        return f"{type(self).__name__} - '{self.currency_id}'"

    @property
    def trajectory(self) -> CurrencyTrajectory:
        """CurrencyTrajectory: Trajectory of the currency."""
        return self._trajectory
