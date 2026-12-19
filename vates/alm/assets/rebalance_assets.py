import logging
import math
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain
from typing import Literal

from vates.alm.assets import BaseAsset


class _AllocationBucket:
    __slots__ = ('name', 'target_amount', 'measure_name', 'existing_assets', 'profile_assets', 'new_assets', 'proceeds')

    def __init__(self, *, name: str, measure_name: str, target_amount: float, existing_assets: Iterable[BaseAsset],
                 profile_assets: Iterable[BaseAsset]):
        self.name: str = name
        self.measure_name: str = measure_name
        self.target_amount: float = target_amount
        self.existing_assets: tuple[BaseAsset, ...] = tuple[BaseAsset](existing_assets)
        self.profile_assets: tuple[BaseAsset, ...] = tuple[BaseAsset](profile_assets)
        self.new_assets: list[BaseAsset] = list[BaseAsset]()
        self.proceeds: float = 0.0

    def apply_target(self, abs_tol: float, rel_tol: float, logger: logging.Logger | None = None) -> None:
        target_amount = self.target_amount
        attr_name = self.measure_name
        current_amount = sum(getattr(obj, attr_name) for obj in self.existing_assets)
        if math.isclose(current_amount, target_amount, abs_tol=abs_tol, rel_tol=rel_tol):
            return
        gap = target_amount - current_amount
        zero_tol = 1e-8
        warn = logger.warning if logger else warnings.warn
        if gap > 0:
            if not self.profile_assets:
                if abs(current_amount) < zero_tol:
                    warn(f"{self.name}: '{attr_name}' of existing assets is zero, cannot scale.", stacklevel=3)
                    return
                self._deal_existing(action="buy", proportion=gap / current_amount)
            else:
                profile_amount = sum(getattr(obj, attr_name) for obj in self.profile_assets)
                if abs(profile_amount) < zero_tol:
                    warn(f"{self.name}: '{attr_name}' of profile assets is zero, cannot scale.", stacklevel=3)
                    return
                self._buy_profile(scale=gap / profile_amount)
        else:
            if abs(current_amount) < zero_tol:
                warn(f"{self.name}: '{attr_name}' of existing assets is zero, cannot scale.", stacklevel=3)
                return
            self._deal_existing(action="sell", proportion=-gap / current_amount)

    def _deal_existing(self, action: Literal["buy", "sell"], proportion: float) -> None:
        mv_bd = sum(getattr(obj, "market_value") for obj in self.existing_assets)
        if action == "buy":
            for obj in self.existing_assets:
                obj.buy_proportion(proportion=proportion)
        else:
            for obj in self.existing_assets:
                obj.sell_proportion(proportion=proportion)
        mv_ad = sum(getattr(obj, "market_value") for obj in self.existing_assets)
        self.proceeds += mv_bd - mv_ad

    def _buy_profile(self, scale: float) -> None:
        for obj in self.profile_assets:
            new_obj = obj.buy_profile(scale=scale)
            if new_obj is not None:  # if not alive, `None` will be return
                self.new_assets.append(new_obj)  # append to list
        self.proceeds -= sum(getattr(obj, "market_value") for obj in self.new_assets)

    def is_target_met(self, abs_tol: float, rel_tol: float) -> bool:
        current_amount = sum(getattr(obj, self.measure_name) for obj in chain(self.existing_assets, self.new_assets))
        target_amount = self.target_amount
        return math.isclose(current_amount, target_amount, rel_tol=rel_tol, abs_tol=abs_tol)


@dataclass(slots=True, frozen=True)
class RebalancedBucket:
    existing_assets: Iterable[BaseAsset] | None
    new_assets: list[BaseAsset]
    proceeds: float
    is_target_met: bool


def rebalance_assets(
    *,
    name: str = "untitled",
    measure_name: str,
    target_amount: float,
    existing_assets: Iterable[BaseAsset] | None,
    profile_assets: Iterable[BaseAsset] | None = None,
    abs_tol: float = 0.0001,
    rel_tol: float = 0.0001,
    logger: logging.Logger | None = None,
) -> RebalancedBucket:
    """Rebalance assets to match the target allocation.

    Args:
        name (str): The asset allocation group name, for messaging only.
        measure_name (str): Named attribute for asset measure.
        target_amount (float): Target allocation amount of the asset measure.
        existing_assets (Iterable[BaseAsset]): Assets to be rebalanced. The asset objects in the list can be
            mutated in-place with scaling up/down.
        profile_assets (Iterable[BaseAsset] | None): Profile assets, if provided, new money assets will be
            purchased from this list, instead of scaling up any object in `existing_assets`.
        abs_tol (float): Absolute tolerance, defaults to 0.0001.
        rel_tol (float): Relative tolerance, defaults to 0.0001.
        logger (logging.Logger | None): Logger to use, defaults to None.

    Returns:
        RebalancedBucket: RebalancedBucket object.

    """
    bucket = _AllocationBucket(name=name, measure_name=measure_name, target_amount=target_amount,
                               existing_assets=existing_assets or [], profile_assets=profile_assets or [])
    bucket.apply_target(abs_tol=abs_tol, rel_tol=rel_tol, logger=logger)
    return RebalancedBucket(existing_assets=existing_assets, new_assets=bucket.new_assets, proceeds=bucket.proceeds,
                            is_target_met=bucket.is_target_met(abs_tol=abs_tol, rel_tol=rel_tol))
