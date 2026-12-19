import numpy as np
import numpy.typing as npt
import pandas as pd
from collections.abc import Mapping, Iterable

from vates._core import ProjModelEngine, time_synchronized, make_proj_variable, TDimArrayVariable
from vates.utils import TimeMarker, time_guard


class SpreadCurveTrajectory:
    __slots__ = ('additive', 'proportional', '_add_terms', '_propn_terms')
    _FIELDS = frozenset({'additive_spread', 'proportional_spread',})
    _TERMS: tuple[int, ...] = (0,)

    def __init__(self, *, model_engine: ProjModelEngine | None, owner: str, tag: str,
                 name_terms: Mapping[str, tuple[str, Iterable[int]]] | None):
        name_terms = dict(name_terms or {})
        resolved_name_terms = {field: name_terms.get(field, (field, self._TERMS)) for field in self._FIELDS}
        def _make(field: str) -> tuple[TDimArrayVariable, Iterable[int]]:
            name, terms = resolved_name_terms[field]
            return make_proj_variable(name, model_engine=model_engine, owner=owner, tag=tag, dims=[terms]), terms
        self.additive, self._add_terms = _make("additive_spread")
        self.proportional, self._propn_terms = _make("proportional_spread")

    def update(self, *, t: int, additive: npt.NDArray[np.float64], proportional: npt.NDArray[np.float64]) -> None:
        n = len(additive)
        self.additive[t] = np.array([0.0 if i >= n else additive[i] for i in self._add_terms])
        n = len(proportional)
        self.proportional[t] = np.array([0.0 if i >= n else proportional[i] for i in self._propn_terms])


@time_synchronized("model_engine")
class SpreadCurve:
    """
    Represents spread information for a financial instrument.

    Attributes:
        spread_id (str): spread identifier.
        _additive (npt.NDArray[np.float64]): Additive spread.
        _proportional (npt.NDArray[np.float64]): Proportional spread (multiplied by risk-free rates).
    """
    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`
    _additive: npt.NDArray[np.float64]
    _proportional: npt.NDArray[np.float64]

    __slots__ = ('__dict__', '__weakref__', 'time', 'period', '_time_marker', 'spread_id',
                 '_additive', '_proportional', '_trajectory',)

    def __init__(
        self,
        spread_id: str,
        *,
        model_engine: ProjModelEngine | None = None,
        output_variable_tag: str = "spread",
        output_variable_name_terms_overrides: Mapping[str, tuple[str, Iterable[int]]] | None = None,
    ) -> None:
        """
        Initialize a Spread object.

        Args:
            spread_id (str): spread identifier.
            output_variable_tag (str): Tag applied to variables in projection output.
            output_variable_name_terms_overrides (Mapping[str, tuple[str, Iterable[int]]] | None): Maps trajectory
                fields to output names and terms.
        """
        self.spread_id: str = spread_id
        self._trajectory: SpreadCurveTrajectory = SpreadCurveTrajectory(model_engine=model_engine, owner=spread_id,
                                                                        tag=output_variable_tag,
                                                                        name_terms=output_variable_name_terms_overrides)
        self._time_marker: TimeMarker = TimeMarker(initial_time=self.time or 0)

    @property
    @time_guard("_time_marker", require_offset=0)
    def additive(self) -> npt.NDArray[np.float64]:
        """npt.NDArray[np.float64]: Additive spread as at period end."""
        return self._additive

    @property
    @time_guard("_time_marker", require_offset=0)
    def proportional(self) -> npt.NDArray[np.float64]:
        """npt.NDArray[np.float64]: Proportional spread (multiplied by risk-free rates) as at period end."""
        return self._proportional

    @time_guard("_time_marker", mark=True)
    def update(self, *, additive: float | npt.NDArray[np.float64] | None = None,
               proportional: float | npt.NDArray[np.float64] | None = None) -> None:
        """
        Update the spread parameters for the current time step.

        Args:
            additive (float | npt.NDArray[np.float64]): Additive spread; if None, the previous value is retained.
            proportional (float | npt.NDArray[np.float64]): Proportional spread (multiplied by risk-free rates);
                if None, the previous value is retained.
        """
        if additive is not None:
            self._additive = np.atleast_1d(additive)
        if proportional is not None:
            self._proportional = np.atleast_1d(proportional)
        self._trajectory.update(t=self.time, additive=self._additive, proportional=self._proportional)

    def __str__(self) -> str:
        return f"{type(self).__name__} - '{self.spread_id}'"

    @property
    def trajectory(self) -> SpreadCurveTrajectory:
        """SpreadTrajectory: Trajectory of the spread."""
        return self._trajectory
