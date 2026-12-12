import pandas as pd
from dataclasses import dataclass
from typing import Literal

from vates._core import ProjModelEngine, time_synchronized, make_proj_variable
from vates.utils import maybe_raise_on_compare

type EADKind = Literal["amortized_cost", "cash_flow"]


@dataclass(slots=True)
class DefaultRiskParams:
    """
    Represents default risk parameters.

    Attributes:
        default_risk_id (str): default risk identifier.
        marginal_prob_of_default (float): Marginal Probability of Default (MPD).
        loss_given_default (float): Loss Given Default (LGD).
        exposure_kind (EADKind): Exposure at Default (EAD) kind, "amortized_cost" or "cash_flow".
        is_affect_decrement (bool): True if default affects decrement.
    """

    marginal_prob_of_default: float
    loss_given_default: float
    exposure_kind: EADKind
    is_affect_decrement: bool
    default_risk_id: str = ""


@time_synchronized("model_engine")
class DefaultRisk:
    """
    Represents default risk information for a financial instrument.

    Attributes:
        default_risk_id (str): default risk identifier.
        _params (DefaultRiskParams): default risk parameters.
    """
    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`
    _params: DefaultRiskParams

    __slots__ = ('__dict__', '__weakref__', 'time', 'period', '_last_update', 'default_risk_id', '_params',
                 'tdv_mpd', 'tdv_lgd',)

    def __init__(
        self,
        default_risk_id: str,
        *,
        model_engine: ProjModelEngine | None = None,
        exposure_kind: EADKind,
        is_affect_decrement: bool,
    ) -> None:
        """
        Initialize a DefaultRisk object.

        Args:
            default_risk_id (str): default risk identifier.
            is_affect_decrement (bool): True if default affects decrement.
            exposure_kind (EADKind): Exposure at Default (EAD) kind, "amortized_cost" or "cash_flow".
        """
        self.default_risk_id: str = default_risk_id
        self._params: DefaultRiskParams = DefaultRiskParams(marginal_prob_of_default=0.0, loss_given_default=1.0,
                                                            exposure_kind=exposure_kind,
                                                            is_affect_decrement=is_affect_decrement)
        tdv_kwargs = {"model_engine": model_engine, "owner": default_risk_id, "tag": 'default_risk'}
        self.tdv_mpd = make_proj_variable("MPD", **tdv_kwargs)
        self.tdv_lgd = make_proj_variable("LGD", **tdv_kwargs)
        self._last_update: int = self.time or 0

    @property
    def marginal_prob_of_default(self) -> float:
        """float: Marginal Probability of Default (MPD)."""
        maybe_raise_on_compare(self._last_update, self.time)
        return self._params.marginal_prob_of_default

    @property
    def exposure_kind(self) -> EADKind:
        """bool: Exposure at Default (EAD) kind, "amortized_cost" or "cash_flow"."""
        return self._params.exposure_kind

    @property
    def is_affect_decrement(self) -> bool:
        """bool: True if default affects decrement."""
        return self._params.is_affect_decrement

    @property
    def loss_given_default(self) -> float:
        """float: Loss Given Default (LGD)."""
        maybe_raise_on_compare(self._last_update, self.time)
        return self._params.loss_given_default

    def update(self, *, marginal_prob_of_default: float | None = None, loss_given_default: float | None = None,
               ) -> None:
        """
        Update the default risk parameters for the current time step.

        Args:
            marginal_prob_of_default (float): Marginal Probability of Default (MPD).
            loss_given_default (float): Loss Given Default (LGD).
        """
        if marginal_prob_of_default is not None:
            self._params.marginal_prob_of_default = marginal_prob_of_default
        if loss_given_default is not None:
            self._params.loss_given_default = loss_given_default
        t = self.time
        self.tdv_mpd[t] = self._params.marginal_prob_of_default
        self.tdv_lgd[t] = self._params.loss_given_default
        self._last_update = t

    def __str__(self) -> str:
        return f"{type(self).__name__} - '{self.default_risk_id}'"
