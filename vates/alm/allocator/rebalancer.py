import math
import pandas as pd
import warnings

from vates._core import ProjModelEngine, time_synchronized, make_proj_variable
from vates.global_conf import CheckMode, GLOBAL_CHECK_MODE
from vates.alm.assets import BaseAsset
from vates.alm.allocator.unallocated_cash import UnallocatedCash
from vates.alm._utils import ObjList

_on_undefined = "zerofill" if GLOBAL_CHECK_MODE == CheckMode.BYPASS else "error"


class _InvestGroup:

    __slots__ = ('target_size', 'size_basis', 'exist_assets', 'profile_assets', 'new_assets', 'exist_size',
                 'new_size', 'proceeds',)

    def __init__(
        self,
        *,
        size_basis: str,
        target_size: float,
        exist_assets: ObjList[BaseAsset] | list[BaseAsset] | None,
        profile_assets: ObjList[BaseAsset] | list[BaseAsset] | None,
    ):
        self.size_basis: str = size_basis
        self.target_size: float = target_size
        if exist_assets is not None and not isinstance(exist_assets, list):
            raise TypeError(f"Invalid type of 'exist_assets': {type(exist_assets)}, expected ('ObjList', 'list').")
        if profile_assets is not None and not isinstance(profile_assets, list):
            raise TypeError(f"Invalid type of 'profile_assets': {type(profile_assets)}, expected ('ObjList', 'list').")
        self.exist_assets: ObjList[BaseAsset] = ObjList[BaseAsset](exist_assets or [])
        self.profile_assets: ObjList[BaseAsset] = ObjList[BaseAsset](profile_assets or [])
        self.new_assets: ObjList[BaseAsset] = ObjList[BaseAsset]()
        self.exist_size: float = self.exist_assets.sum_attr(self.size_basis, on_undefined=_on_undefined)
        self.new_size: float = 0.0
        self.proceeds: float = 0.0

    def rebalance(self, size_abs_tol: float = 0.0001, size_rel_tol: float = 0.0001, msg_head: str = "") -> None:
        target_size, exist_size = self.target_size, self.exist_size
        if math.isclose(exist_size, target_size, abs_tol=size_abs_tol, rel_tol=size_rel_tol):
            return
        if exist_size < target_size:
            if len(self.profile_assets) == 0:
                if abs(exist_size) < 1e-8:
                    warnings.warn(f"{msg_head}: size of existing assets is zero, cannot scale.")
                    return
                self._buy_propn(propn=(target_size - exist_size) / exist_size)
            else:
                profile_size: float = self.profile_assets.sum_attr(self.size_basis, on_undefined=_on_undefined)
                if abs(profile_size) < 1e-8:
                    warnings.warn(f"{msg_head}: size of profile assets is zero, cannot scale.")
                self._buy_profile(scale=(target_size - exist_size) / profile_size)
        else:
            if abs(exist_size) < 1e-8:
                warnings.warn(f"{msg_head}: size of existing assets is zero, cannot scale.")
            self._sell_propn(propn=(exist_size - target_size) / exist_size)
        self.exist_size = self.exist_assets.sum_attr(self.size_basis, on_undefined=_on_undefined)
        self.new_size = self.new_assets.sum_attr(self.size_basis, on_undefined=_on_undefined)

    def _sell_propn(self, propn: float) -> None:
        proceeds = self.exist_assets.sum_attr("market_value", on_undefined=_on_undefined)
        for obj in self.exist_assets:
            obj.sell_propn(propn=propn)
        proceeds -= self.exist_assets.sum_attr("market_value", on_undefined=_on_undefined)  # mv_b/f - mv_a/f
        self.proceeds += proceeds

    def _buy_propn(self, propn: float) -> None:
        proceeds = self.exist_assets.sum_attr("market_value", on_undefined=_on_undefined)
        for obj in self.exist_assets:
            obj.buy_propn(propn=propn)
        proceeds -= self.exist_assets.sum_attr("market_value", on_undefined=_on_undefined)  # mv_b/f - mv_a/f
        self.proceeds += proceeds

    def _buy_profile(self, scale: float) -> None:
        for obj in self.profile_assets:
            new_obj = obj.buy_profile(scale=scale)
            if new_obj is not None:  # if not alive, `None` will be return
                self.new_assets.append(new_obj)  # append to list
        self.proceeds -= self.new_assets.sum_attr("market_value", on_undefined=_on_undefined)


@time_synchronized("model_engine")
class Rebalancer:
    """Manages asset allocation and rebalancing for a fund.

    Groups assets by invest group and applies rebalance policy to sell/buy
    or scale exposure to meet target allocations with tolerances.

    """
    time: int          # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period  # for type hint only, will be injected by decorator `time_synchronized`

    __slots__ = ('__weakref__', 'time', 'period', 'name', 'invest_group_attr_name', 'invest_group_keys', 'size_bases', 'max_epoch', 'epoch',
                 'tdv_tot_size', 'tdv_size_bd', 'tdv_size_ad', 'tdv_wgt_pc_bd', 'tdv_wgt_pc_ad',
                 'tdv_tot_size_ep', 'tdv_size_ep', 'tdv_wgt_pc_ep')

    def __init__(
        self,
        name: str,
        *,
        model_engine: ProjModelEngine | None = None,
        invest_group_attr_name: str,
        invest_group_keys: list[str] | tuple[str, ...],
        size_bases: list[str] | tuple[str, ...],
        max_epoch: int = 0
    ):
        """
        Args:
            name (str): Name.
            model_engine (ProjModelEngine | None): Projection engine used to synchronize time and create output variables.
            invest_group_attr_name (str): Named attribute for investment group.
            invest_group_keys (list[str]): Keys of investment groups.
            size_bases (list[str]): List of asset size bases.
            max_epoch (int): Max epoch to be recorded, defaults to 0.
        """
        self.name: str = name
        self.invest_group_attr_name: str = invest_group_attr_name
        self.invest_group_keys: tuple[str, ...] = tuple(invest_group_keys)
        self.size_bases: tuple[str, ...] = tuple(size_bases)
        self.max_epoch: int = max_epoch
        self.epoch: int = 0

        kwargs = {"model_engine": model_engine, "owner": name, "group": "rebalance"}
        self.tdv_tot_size = make_proj_variable("total_size", **kwargs, dims=[self.size_bases])
        self.tdv_size_bd = make_proj_variable("size_bd", **kwargs, dims=[self.invest_group_keys])
        self.tdv_size_ad = make_proj_variable("size_ad", **kwargs, dims=[self.invest_group_keys])
        self.tdv_wgt_pc_bd = make_proj_variable("%weight_bd", **kwargs, dims=[self.invest_group_keys])
        self.tdv_wgt_pc_ad = make_proj_variable("%weight_ad", **kwargs, dims=[self.invest_group_keys])
        if self.max_epoch > 0:
            epochs = tuple(range(1, self.max_epoch + 1))
            self.tdv_tot_size_ep = make_proj_variable("total_size", **kwargs, dims=[epochs, self.size_bases])
            self.tdv_size_ep = make_proj_variable("size", **kwargs, dims=[epochs, ("bd", "ad"), self.invest_group_keys])
            self.tdv_wgt_pc_ep = make_proj_variable("%weight", **kwargs, dims=[epochs, ("bd", "ad"), self.invest_group_keys])

    def _on_time_change(self) -> None:
        self.epoch = 0

    def rebalance(
        self,
        exist_assets: list[BaseAsset],
        *,
        target_size_dict: dict[str, tuple[str, float]],
        unallocated_cash: UnallocatedCash | None = None,
        profile_assets: list[BaseAsset] | None = None,
        total_size_dict: dict[str, float] | None,
        size_abs_tol: float = 0.0001,
        size_rel_tol: float = 0.0001,
        check_mode: CheckMode = GLOBAL_CHECK_MODE,
        **kwargs
    ) -> float:
        """Rebalance assets in the fund to match the target allocation.

        Args:
            exist_assets (list[BaseAsset]): List of assets to be rebalanced.
            unallocated_cash (UnallocatedCash | None): Unallocated cash object.
            profile_assets (list[BaseAsset] | None): Profile assets for reference.
            target_size_dict: (dict[str, tuple[str, float]]): Dict of target size, {group_key: (size_basis, target_size)}
            total_size_dict (dict[str, float]): Dict of total size for allocation, {size_basis, total_size}.
            size_abs_tol (float): Absolute tolerance for sizing, defaults to 0.0001.
            size_rel_tol (float): Relative tolerance for sizing, defaults to 0.0001.
            check_mode (CheckMode): Check mode for validation against allocation, defaults to `GLOBAL_CHECK_MODE`.

        Returns:
            float: Unallocated cash remaining after rebalancing. When `unallocated_cash` is provided,
                the cash holder is updated and the return value is 0.0.

        """
        t = self.time
        self.epoch += 1
        epoch_idx: int | None = (self.epoch - 1) if self.epoch <= self.max_epoch else None

        total_size_dict = total_size_dict or {}
        for key, val in total_size_dict.items():
            if key in self.size_bases:
                group_idx = self.size_bases.index(key)
                self.tdv_tot_size[t][group_idx] = val
                if epoch_idx is not None:
                    self.tdv_tot_size_ep[t][epoch_idx, group_idx] = val

        invest_groups: dict[str, _InvestGroup] = self._make_invest_groups(target_size_dict=target_size_dict,
                                                                          exist_assets=exist_assets,
                                                                          profile_assets=profile_assets)
        sum_proceeds = 0.0
        for key, group in invest_groups.items():
            group_idx: int | None = self.invest_group_keys.index(key) if key in self.invest_group_keys else None
            tot_size = total_size_dict.get(group.size_basis, float("nan"))
            size = group.exist_size

            if group_idx is not None:
                wgt_pc = size / tot_size * 100
                self.tdv_size_bd[t][group_idx] = size
                self.tdv_wgt_pc_bd[t][group_idx] = wgt_pc
                if epoch_idx is not None:
                    self.tdv_size_ep[t][epoch_idx, 0, group_idx] = size
                    self.tdv_wgt_pc_ep[t][epoch_idx, 0, group_idx] = wgt_pc

            group.rebalance(size_abs_tol=size_abs_tol, size_rel_tol=size_rel_tol, msg_head=f"{self.name}:{key}")
            exist_assets.extend(group.new_assets)  # update the list to include new asset objects
            sum_proceeds += group.proceeds
            size = group.exist_size + group.new_size

            if not math.isclose(size, group.target_size, rel_tol=size_abs_tol, abs_tol=size_abs_tol):
                msg = f"time {t}, invest group '{key}': not satisfy target: {group.target_size}; actual: {size}."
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

    def _make_invest_groups(self, *, target_size_dict: dict[str, tuple[str, float]],
                            exist_assets: list[BaseAsset], profile_assets: list[BaseAsset] | None = None
                            ) -> dict[str, _InvestGroup]:
        keys: list[str] = list(target_size_dict.keys())
        exist_assets_dict: dict[str, list[BaseAsset]] = self._make_assets_dict(exist_assets, keys)
        profile_assets_dict: dict[str, list[BaseAsset]] = self._make_assets_dict(profile_assets, keys)
        res: dict[str, _InvestGroup] = {}
        for key, (size_basis, target_size) in target_size_dict.items():
            res[key] = _InvestGroup(size_basis=size_basis, target_size=target_size,
                                    exist_assets=exist_assets_dict.get(key, None),
                                    profile_assets=profile_assets_dict.get(key, None))
        return res

    def _make_assets_dict(self, assets: list[BaseAsset] | None, keys: list[str]) -> dict[str, list[BaseAsset]]:
        res: dict[str, list[BaseAsset]] = {key: [] for key in keys}
        for obj in (assets or []):
            key: str | None = getattr(obj, self.invest_group_attr_name, None)
            if key is not None and key in res:
                res[key].append(obj)
        return res

    def __call__(self, *args, **kwargs) -> float:
        return self.rebalance(*args, **kwargs)
