import math
import warnings
from dataclasses import dataclass

from vates.global_conf import CheckMode, GLOBAL_CHECK_MODE
from vates.alm.assets import BaseAsset
from vates.alm.funds._object_list import ObjectList

_on_undefined = "zerofill" if GLOBAL_CHECK_MODE == CheckMode.BYPASS else "error"


class _AllocationBucket:
    __slots__ = ('name', 'target_amount', 'measure_name', 'existing_assets', 'profile_assets', 'new_assets', 'proceeds')

    def __init__(self, *, name: str, measure_name: str, target_amount: float, existing_assets: list[BaseAsset],
                 profile_assets: list[BaseAsset]):
        self.name: str = name
        self.measure_name: str = measure_name
        self.target_amount: float = target_amount
        self.existing_assets: ObjectList[BaseAsset] = ObjectList[BaseAsset](existing_assets)
        self.profile_assets: ObjectList[BaseAsset] = ObjectList[BaseAsset](profile_assets)
        self.new_assets: ObjectList[BaseAsset] = ObjectList[BaseAsset]()
        self.proceeds: float = 0.0

    def apply_target(self, abs_tol: float = 0.0001, rel_tol: float = 0.0001) -> None:
        target_amount = self.target_amount
        current_amount = self.existing_assets.sum_attr(self.measure_name, on_undefined=_on_undefined)
        if math.isclose(current_amount, target_amount, abs_tol=abs_tol, rel_tol=rel_tol):
            return
        delta = target_amount - current_amount
        if delta > 0:
            if len(self.profile_assets) == 0:
                if abs(current_amount) < 1e-8:
                    warnings.warn(f"{self.name}: '{self.measure_name}' of existing assets is zero, cannot scale.")
                    return
                self._buy_existing(proportion=delta / current_amount)
            else:
                profile_amount: float = self.profile_assets.sum_attr(self.measure_name, on_undefined=_on_undefined)
                if abs(profile_amount) < 1e-8:
                    warnings.warn(f"{self.name}: '{self.measure_name}' of profile assets is zero, cannot scale.")
                    return
                self._buy_profile(scale=delta / profile_amount)
        else:
            if abs(current_amount) < 1e-8:
                warnings.warn(f"{self.name}: '{self.measure_name}' of existing assets is zero, cannot scale.")
                return
            self._sell_existing(proportion=-delta / current_amount)

    def _sell_existing(self, proportion: float) -> None:
        mv_bd = self.existing_assets.sum_attr("market_value", on_undefined=_on_undefined)
        for obj in self.existing_assets:
            obj.sell_proportion(proportion=proportion)
        mv_ad = self.existing_assets.sum_attr("market_value", on_undefined=_on_undefined)
        self.proceeds += mv_bd - mv_ad

    def _buy_existing(self, proportion: float) -> None:
        mv_bd = self.existing_assets.sum_attr("market_value", on_undefined=_on_undefined)
        for obj in self.existing_assets:
            obj.buy_proportion(proportion=proportion)
        mv_ad = self.existing_assets.sum_attr("market_value", on_undefined=_on_undefined)
        self.proceeds += mv_bd - mv_ad

    def _buy_profile(self, scale: float) -> None:
        for obj in self.profile_assets:
            new_obj = obj.buy_profile(scale=scale)
            if new_obj is not None:  # if not alive, `None` will be return
                self.new_assets.append(new_obj)  # append to list
        self.proceeds -= self.new_assets.sum_attr("market_value", on_undefined=_on_undefined)


@dataclass(slots=True, frozen=True)
class RebalancedBucket:
    existing_assets: list[BaseAsset] | None
    new_assets: list[BaseAsset] | None
    proceeds: float


def rebalance_assets(
    *,
    name: str = "untitled",
    measure_name: str,
    target_amount: float,
    existing_assets: list[BaseAsset] | None,
    profile_assets: list[BaseAsset] | None = None,
    absolute_tolerance: float = 0.0001,
    relative_tolerance: float = 0.0001,
) -> RebalancedBucket:
    """Rebalance assets to match the target allocation.

    Args:
        name (str): The asset allocation group name, for messaging only.
        measure_name (str): Named attribute for asset measure.
        target_amount (float): Target allocation amount of the asset measure.
        existing_assets (list[BaseAsset]): List of assets to be rebalanced. The asset objects in the list can be
            mutated in-place with scaling up/down.
        profile_assets (list[BaseAsset] | None): List of profile assets, if provided, new money assets will be
            purchased from this list, instead of scaling up any object in `existing_assets`.
        absolute_tolerance (float): Absolute tolerance, defaults to 0.0001.
        relative_tolerance (float): Relative tolerance, defaults to 0.0001.

    Returns:
        RebalancedBucket: RebalancedBucket object.

    """
    bucket = _AllocationBucket(name=name, measure_name=measure_name, target_amount=target_amount,
                               existing_assets=existing_assets or [], profile_assets=profile_assets or [])
    bucket.apply_target(abs_tol=absolute_tolerance, rel_tol=relative_tolerance)
    return RebalancedBucket(existing_assets=existing_assets, new_assets=bucket.new_assets, proceeds=bucket.proceeds)
