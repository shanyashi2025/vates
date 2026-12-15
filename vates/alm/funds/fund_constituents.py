from collections.abc import Iterable
from typing import Literal

from vates.global_conf import GLOBAL_CHECK_MODE, CheckMode
from vates.alm.assets import BaseAsset
from vates.alm.liabs import BaseLiability
from vates.alm.funds._object_list import ObjectList
from vates.alm.funds._unallocated_cash import UnallocatedCash

_ON_MISSING_ATTR = "zerofill" if (GLOBAL_CHECK_MODE is CheckMode.IGNORE) else "raise"


class FundConstituents:
    """Container for assets, liabilities, and account-level unallocated cash.

    Attributes:
        _assets (ObjectList): Assets held by the fund.
        _liabilities (ObjectList): Liabilities held by the fund.
        _unalloc_cash (UnallocatedCash): Cash that has not been allocated to a specific asset.
    """

    __slots__ = ("_assets", "_liabilities", "_unalloc_cash")

    def __init__(self) -> None:
        """
        Initialize a FundConstituents.
        """
        self._assets: ObjectList[BaseAsset] = ObjectList[BaseAsset]()
        self._liabilities: ObjectList[BaseLiability] = ObjectList[BaseLiability]()
        self._unalloc_cash: UnallocatedCash = UnallocatedCash()

    @property
    def assets(self) -> ObjectList[BaseAsset]:
        return self._assets

    @property
    def liabilities(self) -> ObjectList[BaseLiability]:
        return self._liabilities

    @property
    def unallocated_cash(self) -> UnallocatedCash:
        """Cash balance holder used for unallocated cash and rebalancing operations."""
        return self._unalloc_cash

    def add_asset(self, obj: BaseAsset | Iterable[BaseAsset], /) -> None:
        """Add asset object(s) to the fund account.

        Args:
            obj (BaseAsset | Iterable[Asset]): Asset(s) to be included.

        """
        if isinstance(obj, Iterable):
            self._assets.extend(obj)
        else:
            self._assets.append(obj)

    def add_liability(self, obj: BaseLiability | Iterable[BaseLiability], /) -> None:
        """Add liability object(s) to the fund account.

        Args:
            obj (BaseLiability | Iterable[BaseLiability]): Liability(s) to be included.

        """
        if isinstance(obj, Iterable):
            self._liabilities.extend(obj)
        else:
            self._liabilities.append(obj)

    def get_asset_attr(self, attr_name: str, /, *, on_missing_attr: Literal["zerofill", "raise"] = _ON_MISSING_ATTR
                       ) -> float:
        """Get the sum of a numeric attribute across all assets.

        Args:
            attr_name (str): Requested asset attribute name.
            on_missing_attr (Literal["zerofill", "raise"]): Return zero or raise when the attribute is missing.

        Returns:
            float: Sum of the requested asset attribute.
        """
        return self._assets.sum_attr(attr_name, on_missing_attr=on_missing_attr)

    def get_liability_attr(self, attr_name: str, /, *,
                           on_missing_attr: Literal["zerofill", "raise"] = _ON_MISSING_ATTR) -> float:
        """Get the sum of a numeric attribute across all liabilities.

        Args:
            attr_name (str): Requested liability attribute name.
            on_missing_attr (Literal["zerofill", "raise"]): Return zero or raise when the attribute is missing.

        Returns:
            float: Sum of the requested liability attribute.
        """
        return self._liabilities.sum_attr(attr_name, on_missing_attr=on_missing_attr)

    @property
    def unallocated_cash_balance(self) -> float:
        """Current balance of cash that has not been allocated to an asset."""
        return self._unalloc_cash.balance

    def adjust_unallocated_cash_balance(self, amount: float) -> None:
        """Adjust the balance of the unallocated cash.

        Args:
            amount (float): Amount to adjust.
        """
        self._unalloc_cash.adjust_balance(amount)

    def accrue_unallocated_cash_interest(self, interest_rate: float) -> None:
        """Apply an interest rate to the unallocated-cash balance.

        Args:
            interest_rate (float): Periodic interest rate. For example, 0.01 represents 1%.
        """
        self._unalloc_cash.accrue_interest(interest_rate)
