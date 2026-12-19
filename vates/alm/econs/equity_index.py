import pandas as pd
from collections.abc import Mapping

from vates._core import ProjModelEngine, time_synchronized, make_proj_variable, TDimVariable
from vates.utils import TimeMarker, time_guard


class EquityIndexTrajectory:
    __slots__ = ('total_return_index', 'price_return_index', 'dividend_yield',)
    _FIELDS = frozenset({'total_return_index', 'price_return_index', 'dividend_yield',})

    def __init__(self, *, model_engine: ProjModelEngine | None, owner: str, tag: str, names: Mapping[str, str] | None):
        names = dict(names or {})
        resolved_names = {field: names.get(field, field) for field in self._FIELDS}
        def _make(field: str) -> TDimVariable:
            return make_proj_variable(resolved_names[field], model_engine=model_engine, owner=owner, tag=tag)
        self.total_return_index: TDimVariable = _make("total_return_index")
        self.price_return_index: TDimVariable = _make("price_return_index")
        self.dividend_yield: TDimVariable = _make("dividend_yield")


@time_synchronized("model_engine")
class EquityIndex:
    """
    Represents an equity index and its time series.

    Attributes:
        index_id (str): Equity index identifier.

    """
    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`

    __slots__ = ('__dict__', '__weakref__', 'time', 'period', '_time_marker', 'index_id',
                 '_total_return_index', '_price_return_index', '_trajectory')

    def __init__(
        self,
        index_id: str,
        *,
        model_engine: ProjModelEngine | None = None,
        total_return_index: float = float("nan"),
        price_return_index: float = float("nan"),
        output_variable_tag: str = "equity_index",
        output_variable_name_overrides: Mapping[str, str] | None = None,
    ) -> None:
        """
        Initialize an EquityIndex object.

        Args:
            index_id (str): Equity index identifier.
            total_return_index (float): Total return index.
            price_return_index (float): Total return index.
            output_variable_tag (str): Tag applied to variables in projection output.
            output_variable_name_overrides (Mapping[str, str] | None): Maps trajectory fields to output names.
        """
        self.index_id: str = index_id
        self._total_return_index: float = total_return_index
        self._price_return_index: float = price_return_index
        self._total_return: float= 0
        self._price_return: float= 0
        self._trajectory: EquityIndexTrajectory = EquityIndexTrajectory(
            model_engine=model_engine, owner=index_id, tag=output_variable_tag, names=output_variable_name_overrides)
        self._time_marker: TimeMarker = TimeMarker(initial_time=self.time or 0)
        t = self.time
        traj = self._trajectory
        traj.total_return_index[t] = total_return_index
        traj.price_return_index[t] = price_return_index

    @property
    @time_guard("_time_marker", require_offset=0)
    def total_return(self) -> float:
        """float: Total return in period."""
        return self._total_return

    @property
    @time_guard("_time_marker", require_offset=0)
    def price_return(self) -> float:
        """float: Price return (capital gain or loss) in period."""
        return self._price_return

    @property
    @time_guard("_time_marker", require_offset=0)
    def dividend_yield(self) -> float:
        """float: Effective dividend yield over the period."""
        return self._total_return - self._price_return

    @property
    @time_guard("_time_marker", require_offset=0)
    def total_return_index(self) -> float:
        """float: Current total return index."""
        return self._total_return_index

    @property
    def total_return_index_prev(self) -> float:
        """float: Previous total return index."""
        return self._trajectory.total_return_index[self.time - 1] if self.time > 0 else float("nan")

    @property
    @time_guard("_time_marker", require_offset=0)
    def price_return_index(self) -> float:
        """float: Current price return index."""
        return self._price_return_index

    @property
    def price_return_index_prev(self) -> float:
        """float: Previous price return index."""
        return self._trajectory.price_return_index[self.time - 1] if self.time > 0 else float("nan")

    @time_guard("_time_marker", mark=True)
    def update(self, *, total_return_index: float| None = None, price_return_index: float| None = None) -> None:
        """
        Update the equity index values for the current time step. The decomposition of total return (TR),
        price return (PR, capital gain or loss) and dividend yield (DY) are: TR = PR + DY

        Args:
            total_return_index (float): Total return index (TRI); if None, the previous value is retained.
            price_return_index (float): Price return index (PRI); if None, the previous value is retained.
        """
        if total_return_index is not None:
            self._total_return_index = total_return_index
        if price_return_index is not None:
            self._price_return_index = price_return_index
        self._total_return = self._total_return_index / self.total_return_index_prev - 1
        self._price_return = self._price_return_index / self.price_return_index_prev - 1

        t = self.time
        traj = self._trajectory
        traj.total_return_index[t] = self._total_return_index
        traj.price_return_index[t] = self._price_return_index
        traj.dividend_yield[t] = self._total_return - self._price_return

    def __str__(self) -> str:
        return f"{type(self).__name__} - '{self.index_id}'"

    @property
    def trajectory(self) -> EquityIndexTrajectory:
        """EquityIndexTrajectory: Trajectory of the equity index."""
        return self._trajectory
