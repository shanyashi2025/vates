import pandas as pd
import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Self, Literal

from vates._core import ProjModelEngine, time_synchronized
from vates.utils import TimeMarker
from vates.alm.econs import Currency


@time_synchronized("model_engine")
class BaseAsset(ABC):
    """
    Abstract base class for all financial assets.

    Attributes:
        _asset_id (str): Unique identifier for the asset.
        _entry_date (pd.Period): Purchase date.
        _currency (Currency): Currency of the asset.
        _measure_to_attr (Mapping[str, str]): Mapping of measure to named attribute, {"MV": "market_value"}
    """
    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`
    _VALUE_ZERO_TOL = 1e-8
    _default_measure_to_attr: dict[str, str] = {}

    __slots__ = ('__dict__', '__weakref__', 'time', 'period', '_time_marker', '_asset_id',
                 '_entry_date', '_currency', '_measure_to_attr',)

    def __init__(
        self,
        *,
        model_engine: ProjModelEngine | None = None,  # will be referenced by decorator `time_synchronized`
        asset_id: str,
        entry_date: pd.Period | None,
        currency: Currency | None,
        measure_to_attr: Mapping[str, str] | None,
        **kwargs
    ):
        """
        Initialize the Asset.

        Args:
            model_engine: Model engine object.
            asset_id (str): Asset identifier.
            entry_date (pd.Period): Entry date; defaults to the period at initialization.
            currency (Currency): Asset currency.
            measure_to_attr (Mapping[str, str]): Mapping of measure to named attribute, {"MV": "market_value"}
        """
        self._asset_id: str = asset_id or str(uuid.uuid4())
        self._entry_date: pd.Period = entry_date or self.period
        self._currency: Currency | None = currency
        self._measure_to_attr: Mapping[str, str] = measure_to_attr or self.__class__._default_measure_to_attr
        self._time_marker: TimeMarker = TimeMarker()
        for key, val in kwargs.items():
            setattr(self, key, val)
        self._time_marker.mark(self.time or 0)

    @property
    def asset_id(self) -> str:
        return self._asset_id

    @property
    def currency(self) -> Currency | None:
        return self._currency

    @property
    def entry_date(self) -> pd.Period:
        return self._entry_date

    @abstractmethod
    def is_alive(self, at: Literal["bop", "eop"], /) -> bool:
        """
        Abstract method for whether asset is alive at the beginning or end of the current period.

        Args:
            at (Literal["bop", "eop"]): "bop"/"eop" tests if the asset is alive at the
                end/beginning of the current period.

        Returns:
            bool: True if asset is alive, False otherwise.
        """
        pass

    @property
    @abstractmethod
    def market_value(self) -> float:
        """
        Abstract property for market value.

        Returns:
            float: Market value (to be implemented by subclasses).
        """
        pass

    @property
    @abstractmethod
    def market_value_prev(self) -> float:
        """
        Abstract property for market value for the previous period's closing value.

        Returns:
            float: Market value for the previous period's closing value (to be implemented by subclasses).
        """
        pass

    @property
    @abstractmethod
    def market_value_bd(self) -> float:
        """
        Abstract property for market value before dealing.

        Returns:
            float: Market value before dealing (to be implemented by subclasses).
        """
        pass

    @abstractmethod
    def roll_forward(self, *args, **kwargs) -> None:
        """
        Abstract method to roll the asset forward in time.
        """
        pass

    @property
    @abstractmethod
    def cash_flow(self) -> float:
        """
        Abstract method to get the cash flow for the asset in period.
        """
        pass

    @property
    @abstractmethod
    def sale_proceeds(self) -> float:
        """
        Abstract property for cash received from selling a proportion of the asset during the period.
        """
        pass

    @property
    @abstractmethod
    def purchase_amount(self) -> float:
        """
        Abstract property for cash paid to purchase a proportion of the asset during the period.
        """
        pass

    @abstractmethod
    def buy_proportion(self, *args, **kwargs):
        """
        Abstract method to buy a proportion of the asset.
        """
        pass

    @abstractmethod
    def sell_proportion(self, *args, **kwargs):
        """
        Abstract method to sell a proportion of the asset.
        """
        pass

    @abstractmethod
    def buy_profile(self, *args, **kwargs) -> Self | None:
        """
        Abstract method to profile purchase a new money asset.
        """
        pass

    def get_measure(self, name: str, /, on_missing_attr: Literal["zerofill", "raise"] = "raise") -> float:
        """
        Return a measure value, resolving mapped names to asset attributes.

        Args:
            name: Measure name or asset attribute.
            on_missing_attr: Return 0.0 if the resolved attribute is missing, or raise.

        Raises:
            AttributeError: If the resolved attribute is missing and `on_missing_attr` is "raise".
        """
        attr_name = self._measure_to_attr.get(name, name)
        return getattr(self, attr_name, 0.0) if on_missing_attr == "zerofill" else getattr(self, attr_name)

    def __str__(self) -> str:
        return f"{type(self).__name__} - '{self.asset_id}'"

    @classmethod
    def _nonzero(cls, val: float, zero_tol: float | None = None) -> float:
        zero_tol = cls._VALUE_ZERO_TOL if zero_tol is None else zero_tol
        return zero_tol if abs(val) < zero_tol else val
