import pandas as pd
from dataclasses import dataclass
from typing import Literal

from vates._core import ProjModelEngine, time_synchronized, make_proj_variable
from vates.utils import TimeMarker, time_guard

type EADKind = Literal["amortized_cost", "cash_flow"]


@dataclass(slots=True)
class DefaultRiskParams:
    """
    Represents default risk parameters.

    Attributes:
        risk_id (str): Default risk identifier.
        cond_prob_of_default (float): Conditional Probability of Default (CPD).
        loss_given_default (float): Loss Given Default (LGD).
        exposure_kind (EADKind): Exposure at Default (EAD) kind, "amortized_cost" or "cash_flow".
        affects_decrement (bool): True if default affects decrement.
    """

    cond_prob_of_default: float
    loss_given_default: float
    exposure_kind: EADKind
    affects_decrement: bool
    risk_id: str = ""


@time_synchronized("model_engine")
class DefaultRisk:
    """
    Represents default risk information for a financial instrument.

    Attributes:
        risk_id (str): default risk identifier.
        _params (DefaultRiskParams): default risk parameters.
    """
    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`
    _params: DefaultRiskParams

    __slots__ = ('__dict__', '__weakref__', 'time', 'period', '_time_marker', 'risk_id', '_params',
                 'tdv_mpd', 'tdv_lgd',)

    def __init__(
        self,
        risk_id: str,
        *,
        model_engine: ProjModelEngine | None = None,
        exposure_kind: EADKind,
        affects_decrement: bool,
    ) -> None:
        """
        Initialize a DefaultRisk object.

        Args:
            risk_id (str): Default risk identifier.
            affects_decrement (bool): True if default affects decrement.
            exposure_kind (EADKind): Exposure at Default (EAD) kind, "amortized_cost" or "cash_flow".
        """
        self.risk_id: str = risk_id
        self._params: DefaultRiskParams = DefaultRiskParams(cond_prob_of_default=0.0, loss_given_default=1.0,
                                                            exposure_kind=exposure_kind,
                                                            affects_decrement=affects_decrement)
        tdv_kwargs = {"model_engine": model_engine, "owner": risk_id, "tag": 'default_risk'}
        self.tdv_mpd = make_proj_variable("MPD", **tdv_kwargs)
        self.tdv_lgd = make_proj_variable("LGD", **tdv_kwargs)
        self._time_marker: TimeMarker = TimeMarker(initial_time=self.time or 0)

    @property
    @time_guard("_time_marker", require_offset=0)
    def cond_prob_of_default(self) -> float:
        """float: Conditional Probability of Default (CPD)."""
        return self._params.cond_prob_of_default

    @property
    def exposure_kind(self) -> EADKind:
        """bool: Exposure at Default (EAD) kind, "amortized_cost" or "cash_flow"."""
        return self._params.exposure_kind

    @property
    def affects_decrement(self) -> bool:
        """bool: True if default affects decrement."""
        return self._params.affects_decrement

    @property
    @time_guard("_time_marker", require_offset=0)
    def loss_given_default(self) -> float:
        """float: Loss Given Default (LGD)."""
        return self._params.loss_given_default

    @time_guard("_time_marker", mark=True)
    def update(self, *, cond_prob_of_default: float | None = None, loss_given_default: float | None = None,
               ) -> None:
        """
        Update the default risk parameters for the current time step.

        Args:
            cond_prob_of_default (float): Conditional Probability of Default (CPD).
            loss_given_default (float): Loss Given Default (LGD).
        """
        if cond_prob_of_default is not None:
            self._params.cond_prob_of_default = cond_prob_of_default
        if loss_given_default is not None:
            self._params.loss_given_default = loss_given_default
        t = self.time
        self.tdv_mpd[t] = self._params.cond_prob_of_default
        self.tdv_lgd[t] = self._params.loss_given_default

    def __str__(self) -> str:
        return f"{type(self).__name__} - '{self.risk_id}'"
