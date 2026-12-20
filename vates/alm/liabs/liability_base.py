import pandas as pd
import uuid
from abc import ABC, abstractmethod

from vates._core import ProjModelEngine, time_synchronized
from vates.utils import TimeMarker
from vates.alm.econs import Currency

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

    __slots__ = ('__dict__', '__weakref__', 'time', 'period', '_time_marker', '_liability_id', '_currency',
                 '_entry_date', )

    def __init__(
        self,
        *,
        model_engine: ProjModelEngine | None = None,  # will be referenced by decorator `time_synchronized`
        liability_id: str,
        currency: Currency | None,
        entry_date: pd.Period | None,
        **kwargs
    ):
        """
        Initialize a liability object.

        Args:
            model_engine: Model engine object.
            liability_id (str): Liability identifier.
            currency (Currency): Currency of the liability.
            entry_date (pd.Period): Entry date of the liability; defaults to the period at initialization.
        """
        self._liability_id: str = liability_id or str(uuid.uuid4())
        self._currency: Currency | None = currency
        self._entry_date: pd.Period = entry_date or self.period
        self._time_marker: TimeMarker = TimeMarker(initial_time=self.time or 0)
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

    @property
    @abstractmethod
    def cash_flow(self) -> float:
        """
        Abstract method to get the cash flow in period.
        """
        pass

    def __str__(self) -> str:
        return f"{type(self).__name__} - '{self._liability_id}'"
