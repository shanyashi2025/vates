import math
import pandas as pd
import uuid
import weakref
from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import Enum, auto
from typing import Self, Literal

from vates._core import ProjModelEngine, time_synchronized
from vates.utils import Lifecycle
from vates.global_conf import CheckMode, GLOBAL_CHECK_MODE
from vates.alm.econs import Currency


class AssetPhase(Enum):
    ROLLED = auto()


@time_synchronized("model_engine")
class BaseAsset(ABC):
    """
    Abstract base class for all financial assets.

    Attributes:
        _model_ref (weakref.ref[ProjModelEngine]): Model engine reference.
        _asset_id (str): Unique identifier for the asset.
        _entry_date (pd.Period): Purchase date.
        _currency (Currency): Currency of the asset.
        _attr_aliases (dict[str, str]): Dict of alias to named attribute, {"MV": "market_value"}
    """
    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`
    _VALUE_ZERO_TOL = 1e-8
    _default_attr_aliases: dict[str, str] = {}

    __slots__ = ('__dict__', '__weakref__', '_model_ref', 'time', 'period', '_lc', '_asset_id',
                 '_entry_date', '_currency', '_attr_aliases',)

    def __init__(
        self,
        *,
        model_engine: ProjModelEngine | None = None,  # will be referenced by decorator `time_synchronized`
        asset_id: str,
        entry_date: pd.Period | None,
        currency: Currency | None,
        attr_aliases: Mapping[str, str] | None,
        **kwargs
    ):
        """
        Initialize the Asset.

        Args:
            model_engine: Model engine object.
            asset_id (str): Asset identifier.
            entry_date (pd.Period): Entry date; defaults to the period at initialization.
            currency (Currency): Asset currency.
            attr_aliases (Mapping[str, str]): Mapping of alias to named attribute, {"MV": "market_value"}
        """
        self._model_ref: weakref.ref[ProjModelEngine] = weakref.ref(model_engine) if model_engine is not None else (lambda: None)
        self._asset_id: str = asset_id or str(uuid.uuid4())
        self._entry_date: pd.Period = entry_date or self.period
        self._currency: Currency | None = currency
        self._attr_aliases: Mapping[str, str] = attr_aliases or self.__class__._default_attr_aliases
        self._lc: Lifecycle[AssetPhase] = Lifecycle[AssetPhase]()
        for key, val in kwargs.items():
            setattr(self, key, val)
        self._lc.mark(AssetPhase.ROLLED, self.time or 0)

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
        return f"{type(self).__name__} - '{self.asset_id}'"

    @classmethod
    def _nonzero(cls, val: float, zero_tol: float | None = None) -> float:
        zero_tol = cls._VALUE_ZERO_TOL if zero_tol is None else zero_tol
        return zero_tol if abs(val) < zero_tol else val

    def control(self, mode: CheckMode = GLOBAL_CHECK_MODE, rel_tol: float = 1e-6, abs_tol: float = 1e-8,
                *args, **kwargs):
        if mode == CheckMode.BYPASS or self.time == 0:
            return
        if not math.isclose(self.market_value_bd + self.purchase_amount - self.sale_proceeds, self.market_value,
                            rel_tol=rel_tol, abs_tol=abs_tol):
            mode.emit(
                f"time {self.time} - {self._asset_id} - FAILED: "
                f"'market_value_bd + purchase_amount - sale_proceeds == market_value'; "
                f"market_value_bd={self.market_value_bd:.4f}, purchase_amount={self.purchase_amount:.4f}, "
                f"sale_proceeds={self.sale_proceeds:.4f}, market_value={self.market_value:.4f}")
