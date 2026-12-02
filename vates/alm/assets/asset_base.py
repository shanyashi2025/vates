import pandas as pd
import uuid
import warnings
import weakref
from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import Enum, auto
from typing import Self, Literal

from vates._core import ProjModelEngine, time_synchronized
from vates.utils import Lifecycle, maybe_raise_on_compare
from vates.global_conf import CheckMode, GLOBAL_CHECK_MODE
from vates.alm.econs import Currency

_IMMUTABLE = (type(None), bool, int, float, str, bytes, tuple, frozenset, pd.Period)

class AssetPhase(Enum):
    PROFILE = auto()
    ROLLED = auto()
    FINALIZED = auto()


@time_synchronized("model_engine")
class BaseAsset(ABC):
    """
    Abstract base class for all financial assets.

    Attributes:
        _model_ref (weakref.ref[ProjModelEngine]): Model engine reference.
        _asset_id (str): Unique identifier for the asset.
        _is_profile (bool): Ture if profile asset, False if existing asset.
        _entry_date (pd.Period): Purchase date.
        _currency (Currency): Currency of the asset.
        _attr_aliases (dict[str, str]): Dict of alias to named attribute, {"MV": "market_value"}
    """
    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`
    _mutable_attr_check: CheckMode = GLOBAL_CHECK_MODE
    _VALUE_ZERO_TOL = 1e-8
    _default_attr_aliases: dict[str, str] = {}

    __slots__ = ('__dict__', '__weakref__', '_model_ref', 'time', 'period', '_lc', '_asset_id', '_is_profile',
                 '_entry_date', '_currency', '_attr_aliases',)

    def __init__(
        self,
        *,
        model_engine: ProjModelEngine | None = None,  # will be referenced by decorator `time_synchronized`
        asset_id: str,
        is_profile: bool,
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
            is_profile (bool): Ture if profile asset, False if existing asset.
            entry_date (pd.Period): Entry date; defaults to the period at initialization.
            currency (Currency): Asset currency.
            attr_aliases (Mapping[str, str]): Mapping of alias to named attribute, {"MV": "market_value"}
        """
        self._model_ref: weakref.ref[ProjModelEngine] = weakref.ref(model_engine) if model_engine is not None else (lambda: None)
        self._asset_id: str = asset_id or str(uuid.uuid4())
        self._is_profile: bool = is_profile
        self._entry_date: pd.Period = entry_date or self.period
        self._currency: Currency | None = currency
        self._attr_aliases: Mapping[str, str] = attr_aliases or self.__class__._default_attr_aliases
        self._lc: Lifecycle[AssetPhase] = Lifecycle[AssetPhase]()
        for key, val in kwargs.items():
            setattr(self, key, val)
        if self._is_profile:
            self._lc.mark(AssetPhase.PROFILE, self.time or 0)
        else:
            self._lc.mark(AssetPhase.ROLLED, self.time or 0)
            self._lc.mark(AssetPhase.FINALIZED, self.time or 0)

    @property
    def asset_id(self) -> str:
        return self._asset_id

    @property
    def is_profile(self) -> bool:
        return self._is_profile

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
    def market_value(self):
        """
        Abstract property for market value.

        Returns:
            float: Market value (to be implemented by subclasses).
        """
        pass

    @abstractmethod
    def roll_forward(self, *args, **kwargs):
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
    def buy_profile(self, *args, **kwargs) -> Self:
        """Return a new, non-profile asset scaled by `scale`; leave self unchanged."""
        pass

    def _copy_dynamic_attrs_to(self, clone, *, check_mode: CheckMode | None = None) -> None:
        if clone is self:
            warnings.warn("Ignore copying attributes to self.")
            return

        if check_mode is None:
            check_mode = self._mutable_attr_check

        for key, val in self.__dict__.items():
            if check_mode == CheckMode.BYPASS:
                pass
            elif not isinstance(val, _IMMUTABLE):
                msg = (f"Dynamic attribute '{key}' on profile '{self._asset_id}' is {type(val).__name__}, which is mutable. "
                       f"Profiles must stay immutable; store mutable metadata elsewhere or register it as shared.")
                if check_mode == CheckMode.ERROR:
                    raise TypeError(msg)
                if check_mode == CheckMode.WARN:
                    warnings.warn(msg)
            setattr(clone, key, val)

    @abstractmethod
    def finalize_period(self, *args, **kwargs):
        """
        Abstract method to record or adjust after-dealing values and close the period.
        """
        pass

    def require_lifecycle(self, phase: AssetPhase, t: int | None = None):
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
        return f"{type(self).__name__} - '{self.asset_id}'"

    @classmethod
    def _ensure_non_zero(cls, val: float) -> float:
        return cls._VALUE_ZERO_TOL if abs(val) < cls._VALUE_ZERO_TOL else val
