import pandas as pd
import uuid
import weakref
from abc import ABC, abstractmethod
from enum import Enum, auto

from vates._core import ProjModelEngine, time_synchronized
from vates.utils import Lifecycle, maybe_raise_on_compare
from vates.alm.econs import Currency

class LiabilityPhase(Enum):
    ROLLED = auto()
    CLOSED = auto()


@time_synchronized("model_engine")
class BaseLiability(ABC):
    """
    Abstract base class for all liability types.

    Attributes:
        _liability_id (str): Liability identifier.
        _currency (Currency): Currency of the liability.
        _entry_date (pd.Period): Entry date of the liability.
    """
    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`
    _default_attr_aliases: dict[str, str] = {}

    __slots__ = ('__dict__', '__weakref__', '_model_ref', 'time', 'period', '_lc', '_liability_id', '_currency',
                 '_entry_date', '_attr_aliases',)

    def __init__(
        self,
        *,
        model_engine: ProjModelEngine | None = None,  # will be referenced by decorator `time_synchronized`
        liability_id: str,
        currency: Currency | None,
        entry_date: pd.Period | None,
        attr_aliases: dict[str, str] | None,
        **kwargs
    ):
        """
        Initialize a liability object.

        Args:
            model_engine: Model engine object.
            liability_id (str): Liability identifier.
            currency (Currency): Currency of the liability.
            entry_date (pd.Period): Entry date of the liability; defaults to the period at initialization.
            attr_aliases (dict[str, str]): Dict of alias to named attribute, {"MATH_RES": "math_reserve"}
        """
        self._model_ref: weakref.ref[ProjModelEngine] = weakref.ref(model_engine) if model_engine is not None else (lambda: None)
        self._liability_id: str = liability_id or str(uuid.uuid4())
        self._currency: Currency | None = currency
        self._entry_date: pd.Period = entry_date or self.period
        self._attr_aliases: dict[str, str] = attr_aliases or self.__class__._default_attr_aliases
        self._lc: Lifecycle[LiabilityPhase] = Lifecycle[LiabilityPhase](created_phase=LiabilityPhase.CLOSED, created_at=self.time or 0)
        for key, val in kwargs.items():
            setattr(self, key, val)

    @property
    def liability_id(self) -> str:
        return self._liability_id

    @property
    def currency(self) -> Currency | None:
        return self._currency

    @property
    def entry_date(self) -> pd.Period:
        return self._entry_date

    @abstractmethod
    def roll_forward(self, *args, **kwargs):
        """
        Abstract method to roll the liability forward in time.
        """
        pass

    @abstractmethod
    def close_dealing(self, *args, **kwargs):
        """
        Abstract method to update the liability after dealing.
        """
        pass

    @property
    @abstractmethod
    def cash_flow(self) -> float:
        """
        Abstract method to get the cash flow in period.
        """
        pass

    def require_lifecycle(self, phase: LiabilityPhase, t: int | None = None):
        t = t if t is not None else self.time
        maybe_raise_on_compare(self._lc[phase], t)

    def __getattr__(self, name):
        try:
            aliases = object.__getattribute__(self, "_attr_aliases")
        except AttributeError:
            raise AttributeError(name) from None

        target = aliases.get(name)

        if target is None or target == name:
            raise AttributeError(name)

        try:
            return object.__getattribute__(self, target)
        except AttributeError:
            raise AttributeError(name) from None

    def __str__(self) -> str:
        return f"{type(self).__name__} - '{self._liability_id}'"
