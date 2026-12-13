import math
import warnings

from vates.global_conf import CheckMode, GLOBAL_CHECK_MODE
from vates.alm.assets import BaseAsset
from vates.alm.funds._object_list import ObjectList
from vates.alm.funds._unallocated_cash import UnallocatedCash

_on_undefined = "zerofill" if GLOBAL_CHECK_MODE == CheckMode.BYPASS else "error"


class _AllocationBucket:
    __slots__ = ('target_amount', 'measure_name', 'existing_assets', 'profile_assets', 'new_assets', 'proceeds')

    def __init__(self, *, measure_name: str, target_amount: float, existing_assets: list[BaseAsset],
                 profile_assets: list[BaseAsset]):
        self.measure_name: str = measure_name
        self.target_amount: float = target_amount
        self.existing_assets: ObjectList[BaseAsset] = ObjectList[BaseAsset](existing_assets)
        self.profile_assets: ObjectList[BaseAsset] = ObjectList[BaseAsset](profile_assets)
        self.new_assets: ObjectList[BaseAsset] = ObjectList[BaseAsset]()
        self.proceeds: float = 0.0

    def apply_target(self, abs_tol: float = 0.0001, rel_tol: float = 0.0001, msg_head: str = "") -> None:
        target_amount = self.target_amount
        current_amount = self.existing_assets.sum_attr(self.measure_name, on_undefined=_on_undefined)
        if math.isclose(current_amount, target_amount, abs_tol=abs_tol, rel_tol=rel_tol):
            return
        delta = target_amount - current_amount
        if delta > 0:
            if len(self.profile_assets) == 0:
                if abs(current_amount) < 1e-8:
                    warnings.warn(f"{msg_head}: '{self.measure_name}' of existing assets is zero, cannot scale.")
                    return
                self._buy_existing(proportion=delta / current_amount)
            else:
                profile_amount: float = self.profile_assets.sum_attr(self.measure_name, on_undefined=_on_undefined)
                if abs(profile_amount) < 1e-8:
                    warnings.warn(f"{msg_head}: '{self.measure_name}' of profile assets is zero, cannot scale.")
                    return
                self._buy_profile(scale=delta / profile_amount)
        else:
            if abs(current_amount) < 1e-8:
                warnings.warn(f"{msg_head}: '{self.measure_name}' of existing assets is zero, cannot scale.")
                return
            self._sell_existing(proportion=-delta / current_amount)

    def _sell_existing(self, proportion: float) -> None:
        proceeds = self.existing_assets.sum_attr("market_value", on_undefined=_on_undefined)
        for obj in self.existing_assets:
            obj.sell_proportion(proportion=proportion)
        proceeds -= self.existing_assets.sum_attr("market_value", on_undefined=_on_undefined)  # mv_b/f - mv_a/f
        self.proceeds += proceeds

    def _buy_existing(self, proportion: float) -> None:
        proceeds = self.existing_assets.sum_attr("market_value", on_undefined=_on_undefined)
        for obj in self.existing_assets:
            obj.buy_proportion(proportion=proportion)
        proceeds -= self.existing_assets.sum_attr("market_value", on_undefined=_on_undefined)  # mv_b/f - mv_a/f
        self.proceeds += proceeds

    def _buy_profile(self, scale: float) -> None:
        for obj in self.profile_assets:
            new_obj = obj.buy_profile(scale=scale)
            if new_obj is not None:  # if not alive, `None` will be return
                self.new_assets.append(new_obj)  # append to list
        self.proceeds -= self.new_assets.sum_attr("market_value", on_undefined=_on_undefined)


def rebalance_assets(
    existing_assets: list[BaseAsset],
    *,
    unallocated_cash: UnallocatedCash,
    target_allocations: dict[str, tuple[str, float]],
    profile_assets: list[BaseAsset] | None = None,
    allocation_group_attr_name: str,
    absolute_tolerance: float = 0.0001,
    relative_tolerance: float = 0.0001,
) -> None:
    """Rebalance assets to match the target allocation.

    Args:
        existing_assets (list[BaseAsset]): List of assets to be rebalanced. The list can be mutated in-place with newly
            purchased profile assets; the asset objects in the list can be mutated in-place with scaling up/down.
        unallocated_cash (UnallocatedCash): `UnallocatedCash` object, holds remaining proceeds (+/-) after rebalancing.
        profile_assets (list[BaseAsset] | None): Profile assets for reference.
        target_allocations: (dict[str, tuple[str, float]]): Dict of target allocations,
            {group: (measure_name, target_amount)}
        allocation_group_attr_name (str): Named attribute for allocation group.
        absolute_tolerance (float): Absolute tolerance, defaults to 0.0001.
        relative_tolerance (float): Relative tolerance, defaults to 0.0001.

    """
    alloc_buckets: list[tuple[str, _AllocationBucket]] = _make_allocation_buckets(target_allocations=target_allocations,
                                                                                  group_by=allocation_group_attr_name,
                                                                                  existing_assets=existing_assets,
                                                                                  profile_assets=profile_assets)
    sum_proceeds = 0.0
    for key, bucket in alloc_buckets:
        bucket.apply_target(abs_tol=absolute_tolerance, rel_tol=relative_tolerance, msg_head=key)
        existing_assets.extend(bucket.new_assets)  # update the list to include new asset objects
        sum_proceeds += bucket.proceeds
    unallocated_cash.adjust_balance(sum_proceeds)


def _make_allocation_buckets(*, target_allocations: dict[str, tuple[str, float]], group_by: str,
                             existing_assets: list[BaseAsset], profile_assets: list[BaseAsset] | None = None
                             ) -> list[tuple[str, _AllocationBucket]]:
    group_keys: list[str] = list(target_allocations.keys())
    existing_assets_by_group: dict[str, list[BaseAsset]] = _make_assets_by_group(existing_assets, group_by, group_keys)
    profile_assets_by_group: dict[str, list[BaseAsset]] = _make_assets_by_group(profile_assets, group_by, group_keys)
    buckets: list[tuple[str, _AllocationBucket]] = []
    for key, (measure_name, target_amount) in target_allocations.items():
        bucket = _AllocationBucket(measure_name=measure_name, target_amount=target_amount,
                                   existing_assets=existing_assets_by_group[key],
                                   profile_assets=profile_assets_by_group[key])
        buckets.append((key, bucket))
    return buckets


def _make_assets_by_group(assets: list[BaseAsset] | None, group_by: str, group_keys: list[str]
                          ) -> dict[str, list[BaseAsset]]:
    assets_by_group: dict[str, list[BaseAsset]] = {key: [] for key in group_keys}
    if assets is None:
        return assets_by_group
    for obj in assets:
        key: str | None = getattr(obj, group_by, None)
        if key is not None and key in assets_by_group:
            assets_by_group[key].append(obj)
    return assets_by_group
