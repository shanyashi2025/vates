import math
import pandas as pd
import warnings

from vates._core import ProjModelEngine, time_synchronized, make_proj_variable
from vates.global_conf import CheckMode, GLOBAL_CHECK_MODE
from vates.alm.assets import BaseAsset
from vates.alm.funds._obj_list import ObjList
from vates.alm.funds._unallocated_cash import UnallocatedCash

_on_undefined = "zerofill" if GLOBAL_CHECK_MODE == CheckMode.BYPASS else "error"


class _AllocationBucket:

    __slots__ = ('target_size', 'size_basis', 'existing_assets', 'profile_assets', 'new_assets', 'existing_size',
                 'new_size', 'proceeds',)

    def __init__(
        self,
        *,
        size_basis: str,
        target_size: float,
        existing_assets: ObjList[BaseAsset] | list[BaseAsset] | None,
        profile_assets: ObjList[BaseAsset] | list[BaseAsset] | None,
    ):
        self.size_basis: str = size_basis
        self.target_size: float = target_size
        if existing_assets is not None and not isinstance(existing_assets, list):
            raise TypeError(f"Invalid type of 'existing_assets': {type(existing_assets)}, expected ('ObjList', 'list').")
        if profile_assets is not None and not isinstance(profile_assets, list):
            raise TypeError(f"Invalid type of 'profile_assets': {type(profile_assets)}, expected ('ObjList', 'list').")
        self.existing_assets: ObjList[BaseAsset] = ObjList[BaseAsset](existing_assets or [])
        self.profile_assets: ObjList[BaseAsset] = ObjList[BaseAsset](profile_assets or [])
        self.new_assets: ObjList[BaseAsset] = ObjList[BaseAsset]()
        self.existing_size: float = self.existing_assets.sum_attr(self.size_basis, on_undefined=_on_undefined)
        self.new_size: float = 0.0
        self.proceeds: float = 0.0

    def apply_target(self, size_abs_tol: float = 0.0001, size_rel_tol: float = 0.0001, msg_head: str = ""
                     ) -> None:
        target_size, existing_size = self.target_size, self.existing_size
        if math.isclose(existing_size, target_size, abs_tol=size_abs_tol, rel_tol=size_rel_tol):
            return
        if existing_size < target_size:
            if len(self.profile_assets) == 0:
                if abs(existing_size) < 1e-8:
                    warnings.warn(f"{msg_head}: size of existing assets is zero, cannot scale.")
                    return
                self._buy_existing(proportion=(target_size - existing_size) / existing_size)
            else:
                profile_size: float = self.profile_assets.sum_attr(self.size_basis, on_undefined=_on_undefined)
                if abs(profile_size) < 1e-8:
                    warnings.warn(f"{msg_head}: size of profile assets is zero, cannot scale.")
                self._buy_profile(scale=(target_size - existing_size) / profile_size)
        else:
            if abs(existing_size) < 1e-8:
                warnings.warn(f"{msg_head}: size of existing assets is zero, cannot scale.")
            self._sell_existing(proportion=(existing_size - target_size) / existing_size)
        self.existing_size = self.existing_assets.sum_attr(self.size_basis, on_undefined=_on_undefined)
        self.new_size = self.new_assets.sum_attr(self.size_basis, on_undefined=_on_undefined)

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


@time_synchronized("model_engine")
class AssetRebalancer:
    """Manages asset allocation and rebalancing.

    Groups assets by allocation group and applies rebalance policy to sell/buy
    or scale exposure to meet target allocations with tolerances.

    """
    time: int          # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period  # for type hint only, will be injected by decorator `time_synchronized`

    __slots__ = ('__weakref__', 'time', 'period', 'name', 'allocation_group_attr_name', 'allocation_group_keys', 'size_bases',
                 'max_epoch', 'epoch', 'tdv_tot_size', 'tdv_size_bd', 'tdv_size_ad', 'tdv_wgt_pc_bd', 'tdv_wgt_pc_ad',
                 'tdv_tot_size_ep', 'tdv_size_ep', 'tdv_wgt_pc_ep')

    def __init__(
        self,
        name: str,
        *,
        model_engine: ProjModelEngine | None = None,
        allocation_group_attr_name: str,
        allocation_group_keys: list[str] | tuple[str, ...],
        size_bases: list[str] | tuple[str, ...],
        max_epoch: int = 0
    ):
        """
        Args:
            name (str): Name.
            model_engine (ProjModelEngine | None): Projection engine used to synchronize time and create output variables.
            allocation_group_attr_name (str): Named attribute for allocation group.
            allocation_group_keys (list[str]): Keys of allocation group.
            size_bases (list[str]): List of asset size bases.
            max_epoch (int): Max epoch to be recorded, defaults to 0.
        """
        self.name: str = name
        self.allocation_group_attr_name: str = allocation_group_attr_name
        self.allocation_group_keys: tuple[str, ...] = tuple(allocation_group_keys)
        self.size_bases: tuple[str, ...] = tuple(size_bases)
        self.max_epoch: int = max_epoch
        self.epoch: int = 0

        kwargs = {"model_engine": model_engine, "owner": name, "group": "rebalance"}
        self.tdv_tot_size = make_proj_variable("total_size", **kwargs, dims=[self.size_bases])
        self.tdv_size_bd = make_proj_variable("size_bd", **kwargs, dims=[self.allocation_group_keys])
        self.tdv_size_ad = make_proj_variable("size_ad", **kwargs, dims=[self.allocation_group_keys])
        self.tdv_wgt_pc_bd = make_proj_variable("%weight_bd", **kwargs, dims=[self.allocation_group_keys])
        self.tdv_wgt_pc_ad = make_proj_variable("%weight_ad", **kwargs, dims=[self.allocation_group_keys])
        if self.max_epoch > 0:
            epochs = tuple(range(1, self.max_epoch + 1))
            self.tdv_tot_size_ep = make_proj_variable("total_size", **kwargs, dims=[epochs, self.size_bases])
            self.tdv_size_ep = make_proj_variable("size", **kwargs, dims=[epochs, ("bd", "ad"), self.allocation_group_keys])
            self.tdv_wgt_pc_ep = make_proj_variable("%weight", **kwargs, dims=[epochs, ("bd", "ad"), self.allocation_group_keys])

    def _on_time_change(self) -> None:
        self.epoch = 0

    def rebalance(
        self,
        existing_assets: list[BaseAsset],
        *,
        target_sizes: dict[str, tuple[str, float]],
        unallocated_cash: UnallocatedCash | None = None,
        profile_assets: list[BaseAsset] | None = None,
        total_sizes: dict[str, float] | None,
        size_absolute_tolerance: float = 0.0001,
        size_relative_tolerance: float = 0.0001,
        check_mode: CheckMode = GLOBAL_CHECK_MODE,
        **kwargs
    ) -> float:
        """Rebalance assets to match the target allocation.

        Args:
            existing_assets (list[BaseAsset]): List of assets to be rebalanced.
            unallocated_cash (UnallocatedCash | None): Unallocated cash object.
            profile_assets (list[BaseAsset] | None): Profile assets for reference.
            target_sizes: (dict[str, tuple[str, float]]): Dict of target size, {group_key: (size_basis, target_size)}
            total_sizes (dict[str, float]): Dict of total size for allocation, {size_basis, total_size}.
            size_absolute_tolerance (float): Absolute tolerance for sizing, defaults to 0.0001.
            size_relative_tolerance (float): Relative tolerance for sizing, defaults to 0.0001.
            check_mode (CheckMode): Check mode for validation against allocation, defaults to `GLOBAL_CHECK_MODE`.

        Returns:
            float: Unallocated cash remaining after rebalancing. When `unallocated_cash` is provided,
                the cash holder is updated and the return value is 0.0.

        """
        t = self.time
        self.epoch += 1
        epoch_idx: int | None = (self.epoch - 1) if self.epoch <= self.max_epoch else None

        total_sizes = total_sizes or {}
        for key, val in total_sizes.items():
            if key in self.size_bases:
                group_idx = self.size_bases.index(key)
                self.tdv_tot_size[t][group_idx] = val
                if epoch_idx is not None:
                    self.tdv_tot_size_ep[t][epoch_idx, group_idx] = val

        alloc_buckets: dict[str, _AllocationBucket] = self._make_allocation_buckets(target_sizes=target_sizes,
                                                                                    existing_assets=existing_assets,
                                                                                    profile_assets=profile_assets)
        sum_proceeds = 0.0
        for key, bucket in alloc_buckets.items():
            group_idx: int | None = self.allocation_group_keys.index(key) if key in self.allocation_group_keys else None
            tot_size = total_sizes.get(bucket.size_basis, float("nan"))
            size = bucket.existing_size

            if group_idx is not None:
                wgt_pc = size / tot_size * 100
                self.tdv_size_bd[t][group_idx] = size
                self.tdv_wgt_pc_bd[t][group_idx] = wgt_pc
                if epoch_idx is not None:
                    self.tdv_size_ep[t][epoch_idx, 0, group_idx] = size
                    self.tdv_wgt_pc_ep[t][epoch_idx, 0, group_idx] = wgt_pc

            bucket.apply_target(size_abs_tol=size_absolute_tolerance, size_rel_tol=size_relative_tolerance,
                                msg_head=f"{self.name}:{key}")
            existing_assets.extend(bucket.new_assets)  # update the list to include new asset objects
            sum_proceeds += bucket.proceeds
            size = bucket.existing_size + bucket.new_size

            if not math.isclose(size, bucket.target_size, rel_tol=size_absolute_tolerance, abs_tol=size_absolute_tolerance):
                msg = f"time {t}, allocation group '{key}': not satisfy target: {bucket.target_size}; actual: {size}."
                if check_mode == CheckMode.ERROR:
                    raise ValueError(msg)
                warnings.warn(msg)

            if group_idx is not None:
                wgt_pc = size / tot_size * 100
                self.tdv_size_ad[t][group_idx] = size
                self.tdv_wgt_pc_ad[t][group_idx] = wgt_pc
                if epoch_idx is not None:
                    self.tdv_size_ep[t][epoch_idx, 1, group_idx] = size
                    self.tdv_wgt_pc_ep[t][epoch_idx, 1, group_idx] = wgt_pc

        if unallocated_cash is not None:
            unallocated_cash += sum_proceeds
            return 0.0
        else:
            return sum_proceeds

    def _make_allocation_buckets(self, *, target_sizes: dict[str, tuple[str, float]],
                                 existing_assets: list[BaseAsset], profile_assets: list[BaseAsset] | None = None
                                 ) -> dict[str, _AllocationBucket]:
        keys: list[str] = list(target_sizes.keys())
        existing_assets_by_group: dict[str, list[BaseAsset]] = self._make_assets_by_group(existing_assets, keys)
        profile_assets_by_group: dict[str, list[BaseAsset]] = self._make_assets_by_group(profile_assets, keys)
        res: dict[str, _AllocationBucket] = {}
        for key, (size_basis, target_size) in target_sizes.items():
            res[key] = _AllocationBucket(size_basis=size_basis, target_size=target_size,
                                         existing_assets=existing_assets_by_group.get(key, None),
                                         profile_assets=profile_assets_by_group.get(key, None))
        return res

    def _make_assets_by_group(self, assets: list[BaseAsset] | None, keys: list[str]) -> dict[str, list[BaseAsset]]:
        res: dict[str, list[BaseAsset]] = {key: [] for key in keys}
        for obj in (assets or []):
            key: str | None = getattr(obj, self.allocation_group_attr_name, None)
            if key is not None and key in res:
                res[key].append(obj)
        return res

    def __call__(self, *args, **kwargs) -> float:
        return self.rebalance(*args, **kwargs)
