import math
import warnings

from vates.global_conf import CheckMode, GLOBAL_CHECK_MODE
from vates.alm.assets import BaseAsset
from vates.alm.funds._object_list import ObjectList

_on_undefined = "zerofill" if GLOBAL_CHECK_MODE == CheckMode.BYPASS else "error"


class _AllocationBucket:
    __slots__ = ('target_level', 'metric', 'existing_assets', 'profile_assets', 'new_assets', 'proceeds')

    def __init__(self, *, metric: str, target_level: float, existing_assets: list[BaseAsset],
                 profile_assets: list[BaseAsset]):
        self.metric: str = metric
        self.target_level: float = target_level
        if existing_assets is not None and not isinstance(existing_assets, list):
            raise TypeError(
                f"Invalid type of 'existing_assets': {type(existing_assets)}, expected 'list'.")
        if profile_assets is not None and not isinstance(profile_assets, list):
            raise TypeError(f"Invalid type of 'profile_assets': {type(profile_assets)}, expected 'list'.")
        self.existing_assets: ObjectList[BaseAsset] = ObjectList[BaseAsset](existing_assets or [])
        self.profile_assets: ObjectList[BaseAsset] = ObjectList[BaseAsset](profile_assets or [])
        self.new_assets: ObjectList[BaseAsset] = ObjectList[BaseAsset]()
        self.proceeds: float = 0.0

    def apply_target(self, abs_tol: float = 0.0001, rel_tol: float = 0.0001, msg_head: str = "") -> None:
        target_level = self.target_level
        current_level = self.existing_assets.sum_attr(self.metric, on_undefined=_on_undefined)
        if math.isclose(current_level, target_level, abs_tol=abs_tol, rel_tol=rel_tol):
            return
        if current_level < target_level:
            if len(self.profile_assets) == 0:
                if abs(current_level) < 1e-8:
                    warnings.warn(f"{msg_head}: '{self.metric}' of existing assets is zero, cannot scale.")
                    return
                self._buy_existing(proportion=(target_level - current_level) / current_level)
            else:
                profile_level: float = self.profile_assets.sum_attr(self.metric, on_undefined=_on_undefined)
                if abs(profile_level) < 1e-8:
                    warnings.warn(f"{msg_head}: '{self.metric}' of profile assets is zero, cannot scale.")
                self._buy_profile(scale=(target_level - current_level) / profile_level)
        else:
            if abs(current_level) < 1e-8:
                warnings.warn(f"{msg_head}: '{self.metric}' of existing assets is zero, cannot scale.")
            self._sell_existing(proportion=(current_level - target_level) / current_level)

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
    target_levels: dict[str, tuple[str, float]],
    profile_assets: list[BaseAsset] | None = None,
    allocation_group_attr_name: str,
    absolute_tolerance: float = 0.0001,
    relative_tolerance: float = 0.0001,
) -> float:
    """Rebalance assets to match the target allocation.

    Args:
        existing_assets (list[BaseAsset]): List of assets to be rebalanced.
        profile_assets (list[BaseAsset] | None): Profile assets for reference.
        target_levels: (dict[str, tuple[str, float]]): Dict of target level, {group: (metric, target_level)}
        allocation_group_attr_name (str): Named attribute for allocation group.
        absolute_tolerance (float): Absolute tolerance, defaults to 0.0001.
        relative_tolerance (float): Relative tolerance, defaults to 0.0001.

    Returns:
        float: Unallocated cash remaining after rebalancing.

    """
    alloc_buckets: list[tuple[str, _AllocationBucket]] = _make_allocation_buckets(target_levels=target_levels,
                                                                                  group_by=allocation_group_attr_name,
                                                                                  existing_assets=existing_assets,
                                                                                  profile_assets=profile_assets)
    sum_proceeds = 0.0
    for key, bucket in alloc_buckets:
        bucket.apply_target(abs_tol=absolute_tolerance, rel_tol=relative_tolerance, msg_head=key)
        existing_assets.extend(bucket.new_assets)  # update the list to include new asset objects
        sum_proceeds += bucket.proceeds
    return sum_proceeds


def _make_allocation_buckets(*, target_levels: dict[str, tuple[str, float]], group_by: str,
                             existing_assets: list[BaseAsset], profile_assets: list[BaseAsset] | None = None
                             ) -> list[tuple[str, _AllocationBucket]]:
    group_keys: list[str] = list(target_levels.keys())
    existing_assets_by_group: dict[str, list[BaseAsset]] = _make_assets_by_group(existing_assets, group_by, group_keys)
    profile_assets_by_group: dict[str, list[BaseAsset]] = _make_assets_by_group(profile_assets, group_by, group_keys)
    res: list[tuple[str, _AllocationBucket]] = []
    for key, (metric, target_level) in target_levels.items():
        bucket = _AllocationBucket(metric=metric, target_level=target_level,
                                   existing_assets=existing_assets_by_group[key],
                                   profile_assets=profile_assets_by_group[key])
        res.append((key, bucket))
    return res


def _make_assets_by_group(assets: list[BaseAsset] | None, group_by: str, group_keys: list[str]
                          ) -> dict[str, list[BaseAsset]]:
    res: dict[str, list[BaseAsset]] = {key: [] for key in group_keys}
    if assets is None:
        return res
    for obj in assets:
        key: str | None = getattr(obj, group_by, None)
        if key is not None and key in res:
            res[key].append(obj)
    return res
