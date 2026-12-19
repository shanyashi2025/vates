import numpy as np
import pandas as pd
from typing import Literal

from vates._core import ProjModelEngine, time_synchronized, TDimVariable, TDimArrayVariable, make_proj_variable
from vates.global_conf import GLOBAL_CHECK_MODE, CheckMode
from vates.utils import maybe_raise_on_compare
from vates.alm import BaseAsset, BaseLiability

from .utils import sum_attr, sum_attr_by_group

_ON_MISSING_ATTR = "zerofill" if GLOBAL_CHECK_MODE == CheckMode.IGNORE else "raise"


@time_synchronized("model_engine")
class AssetRecorder:
    """Performs aggregation and performance calculations for a fund.

    Computes asset aggregates, investment returns, and
    stores time-dimensioned arrays for reporting by class and total.

    Attributes:

    """
    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`

    __slots__ = (
        '__weakref__', 'time', 'period', '_objs',
        'categories', 'category_attr_name', 'report_bases',
        'allocation_group_attr_name', 'allocation_group_keys', 'size_measure_name', 'total_size',
        'tot_cf', 'cat_cf',
        'tot_mv_op', 'tot_mv_bd', 'tot_mv_ad', 'cat_mv_op', 'cat_mv_bd', 'cat_mv_ad',
        'tot_rv_op', 'tot_rv_bd', 'tot_rv_ad', 'cat_rv_op', 'cat_rv_bd', 'cat_rv_ad',
        'tot_ret_bd', 'tot_ror_bd', 'tot_ret_ad', 'tot_ror_ad',
        'cat_ret_bd', 'cat_ror_bd', 'cat_ret_ad', 'cat_ror_ad',
        'tdv_tot_cf', 'tdv_tot_mv_bd', 'tdv_tot_mv_ad', 'tdv_tot_rv_bd', 'tdv_tot_rv_ad',
        'tdv_tot_ret_bd', 'tdv_tot_ror_pc_bd', 'tdv_tot_ret_ad', 'tdv_tot_ror_pc_ad',
        'tdv_cat_cf', 'tdv_cat_mv_bd', 'tdv_cat_mv_ad', 'tdv_cat_rv_bd', 'tdv_cat_rv_ad',
        'tdv_cat_ret_bd', 'tdv_cat_ror_pc_bd', 'tdv_cat_ret_ad', 'tdv_cat_ror_pc_ad',
        'tdv_tot_size', 'tdv_size_bd', 'tdv_size_ad', 'tdv_wgt_pc_bd', 'tdv_wgt_pc_ad',
    )

    def __init__(
        self,
        *,
        name: str,
        model_engine: ProjModelEngine | None = None,
        assets: list[BaseAsset],
        categories: list[str] | tuple[str, ...],
        category_attr_name: str,
        report_bases: list[str] | tuple[str, ...],
        allocation_group_attr_name: str,
        allocation_group_keys: list[str] | tuple[str, ...],
        size_measure_name: str,
    ):
        self._objs: list[BaseAsset] = assets
        self.categories: list[str] | tuple[str, ...] = categories
        self.category_attr_name: str = category_attr_name
        self.report_bases: list[str] | tuple[str, ...] = report_bases
        self.allocation_group_attr_name: str = allocation_group_attr_name
        self.allocation_group_keys: tuple[str, ...] = tuple(allocation_group_keys)
        self.size_measure_name: str = size_measure_name
        self.total_size: float = float("nan")
        n_cat, n_bas = len(self.categories), len(self.report_bases)
        self.tot_cf: float = float("nan")
        self.cat_cf: np.ndarray = np.empty(n_cat)
        self.tot_mv_op: float = float("nan")
        self.tot_mv_bd: float = float("nan")
        self.tot_mv_ad: float = float("nan")
        self.cat_mv_op: np.ndarray = np.empty(n_cat)
        self.cat_mv_bd: np.ndarray = np.empty(n_cat)
        self.cat_mv_ad: np.ndarray = np.empty(n_cat)
        self.tot_rv_op: np.ndarray = np.empty(n_bas)
        self.tot_rv_bd: np.ndarray = np.empty(n_bas)
        self.tot_rv_ad: np.ndarray = np.empty(n_bas)
        self.tot_ret_bd: np.ndarray = np.empty(n_bas)
        self.tot_ror_bd: np.ndarray = np.empty(n_bas)
        self.tot_ret_ad: np.ndarray = np.empty(n_bas)
        self.tot_ror_ad: np.ndarray = np.empty(n_bas)
        self.cat_rv_op: np.ndarray = np.empty(shape=(n_cat, n_bas))
        self.cat_rv_bd: np.ndarray = np.empty(shape=(n_cat, n_bas))
        self.cat_rv_ad: np.ndarray = np.empty(shape=(n_cat, n_bas))
        self.cat_ret_bd: np.ndarray = np.empty(shape=(n_cat, n_bas))
        self.cat_ror_bd: np.ndarray = np.empty(shape=(n_cat, n_bas))
        self.cat_ret_ad: np.ndarray = np.empty(shape=(n_cat, n_bas))
        self.cat_ror_ad: np.ndarray = np.empty(shape=(n_cat, n_bas))

        # Initialize time-dimensioned variables for output
        # dims = None
        create_tdv = lambda x: make_proj_variable(x, model_engine=model_engine, owner=name, tag='fund')
        self.tdv_tot_cf: TDimVariable = create_tdv("totass_cash_flow")
        self.tdv_tot_mv_bd: TDimVariable = create_tdv("totass_mv_bd")
        self.tdv_tot_mv_ad: TDimVariable = create_tdv("totass_mv_ad")

        if report_bases:
            # dims = bases
            create_tdv = lambda x: make_proj_variable(x, model_engine=model_engine, owner=name, tag='fund',
                                                      dims=[report_bases])
            self.tdv_tot_rv_bd: TDimArrayVariable = create_tdv("totass_rep_value_bd")
            self.tdv_tot_rv_ad: TDimArrayVariable = create_tdv("totass_rep_value_ad")
            self.tdv_tot_ret_bd: TDimArrayVariable = create_tdv("totass_inv_ret_bd")
            self.tdv_tot_ror_pc_bd: TDimArrayVariable = create_tdv("%totass_ror_bd")
            self.tdv_tot_ret_ad: TDimArrayVariable = create_tdv("totass_inv_ret_ad")
            self.tdv_tot_ror_pc_ad: TDimArrayVariable = create_tdv("%totass_ror_ad")
        if categories:
            # dims = categories
            create_tdv = lambda x: make_proj_variable(x, model_engine=model_engine, owner=name, tag='fund',
                                                      dims=[categories])
            self.tdv_cat_cf: TDimArrayVariable = create_tdv("asset_cash_flow")
            self.tdv_cat_mv_bd: TDimArrayVariable = create_tdv("asset_mv_bd")
            self.tdv_cat_mv_ad: TDimArrayVariable = create_tdv("asset_mv_ad")
        if categories and report_bases:
            # dims = categories, bases
            create_tdv = lambda x: make_proj_variable(x, model_engine=model_engine, owner=name, tag='fund',
                                                      dims=[categories, report_bases])
            self.tdv_cat_rv_bd: TDimArrayVariable = create_tdv("asset_rep_value_bd")
            self.tdv_cat_rv_ad: TDimArrayVariable = create_tdv("asset_rep_value_ad")
            self.tdv_cat_ret_bd: TDimArrayVariable = create_tdv("asset_inv_ret_bd")
            self.tdv_cat_ror_pc_bd: TDimArrayVariable = create_tdv("%asset_ror_bd")
            self.tdv_cat_ret_ad: TDimArrayVariable = create_tdv("asset_inv_ret_ad")
            self.tdv_cat_ror_pc_ad: TDimArrayVariable = create_tdv("%asset_ror_ad")

        self.tdv_tot_size = make_proj_variable("total_size", model_engine=model_engine, owner=name, tag='rebalance')
        create_tdv = lambda x: make_proj_variable(x, model_engine=model_engine, owner=name, tag='rebalance',
                                                  dims=[self.allocation_group_keys])
        self.tdv_size_bd = create_tdv("size_bd")
        self.tdv_size_ad = create_tdv("size_ad")
        self.tdv_wgt_pc_bd = create_tdv("%weight_bd")
        self.tdv_wgt_pc_ad = create_tdv("%weight_ad")

    @property
    def total_cash_flow(self) -> float:
        return self.tot_cf

    @property
    def total_market_value_bd(self) -> float:
        return self.tot_mv_bd

    @property
    def total_market_value_ad(self) -> float:
        return self.tot_mv_ad

    def get_category_cash_flow(self, category: str) -> float:
        return self.cat_cf[self.categories.index(category)]

    def report_bd(self, kind: Literal["report_value", "investment_return", "rate_of_return"],
                  basis: str, category: str | None = None) -> float:
        bas_idx = self.report_bases.index(basis)
        if category is None:
            if kind == "report_value": return self.tot_rv_bd[bas_idx]
            elif kind == "investment_return": return self.tot_ret_bd[bas_idx]
            elif kind == "rate_of_return": return self.tot_ror_bd[bas_idx]
            else: return float("nan")
        else:
            cat_idx = self.categories.index(category)
            if kind == "report_value": return self.cat_rv_bd[cat_idx, bas_idx]
            elif kind == "investment_return": return self.cat_ret_bd[cat_idx, bas_idx]
            elif kind == "rate_of_return": return self.cat_ror_bd[cat_idx, bas_idx]
            else: return float("nan")

    def report_ad(self, kind: Literal["report_value", "investment_return", "rate_of_return"],
                  basis: str, category: str | None = None) -> float:
        bas_idx = self.report_bases.index(basis)
        if category is None:
            if kind == "report_value": return self.tot_rv_ad[bas_idx]
            elif kind == "investment_return": return self.tot_ret_ad[bas_idx]
            elif kind == "rate_of_return": return self.tot_ror_ad[bas_idx]
            else: return float("nan")
        else:
            cat_idx = self.categories.index(category)
            if kind == "report_value": return self.cat_rv_ad[cat_idx, bas_idx]
            elif kind == "investment_return": return self.cat_ret_ad[cat_idx, bas_idx]
            elif kind == "rate_of_return": return self.cat_ror_ad[cat_idx, bas_idx]
            else: return float("nan")

    def retrieve(
        self,
        t: int,
        kind: Literal["cash_flow", "market_value_bd", "market_value_ad", "report_value_bd", "report_value_ad",
            "investment_return_bd", "investment_return_ad", "rate_of_return_bd", "rate_of_return_ad"],
        basis: str | None = None, category: str | None = None
    ) -> float:
        maybe_raise_on_compare(t, must_ge=0, must_le=self.time)
        bas_idx = self.report_bases.index(basis) if basis else len(self.report_bases) + 1
        if category is None:
            if kind == "cash_flow": return self.tdv_tot_cf[t]
            elif kind == "market_value_bd": return self.tdv_tot_mv_bd[t]
            elif kind == "market_value_ad": return self.tdv_tot_mv_ad[t]
            elif kind == "report_value_bd": return self.tdv_tot_rv_bd[t][bas_idx]
            elif kind == "report_value_ad": return self.tdv_tot_rv_ad[t][bas_idx]
            elif kind == "investment_return_bd": return self.tdv_tot_ret_bd[t][bas_idx]
            elif kind == "investment_return_ad": return self.tdv_tot_ret_ad[t][bas_idx]
            elif kind == "rate_of_return_bd": return self.tdv_tot_ror_pc_bd[t][bas_idx] / 100
            elif kind == "rate_of_return_ad": return self.tdv_tot_ror_pc_ad[t][bas_idx] / 100
            else: return float("nan")
        else:
            cat_idx = self.categories.index(category)
            if kind == "cash_flow": return self.tdv_cat_cf[t][cat_idx]
            elif kind == "market_value_bd": return self.tdv_cat_mv_bd[t][cat_idx]
            elif kind == "market_value_ad": return self.tdv_cat_mv_ad[t][cat_idx]
            elif kind == "report_value_bd": return self.tdv_cat_rv_bd[t][cat_idx, bas_idx]
            elif kind == "report_value_ad": return self.tdv_cat_rv_ad[t][cat_idx, bas_idx]
            elif kind == "investment_return_bd": return self.tdv_cat_ret_bd[t][cat_idx, bas_idx]
            elif kind == "investment_return_ad": return self.tdv_cat_ret_ad[t][cat_idx, bas_idx]
            elif kind == "rate_of_return_bd": return self.tdv_cat_ror_pc_bd[t][cat_idx, bas_idx] / 100
            elif kind == "rate_of_return_ad": return self.tdv_cat_ror_pc_ad[t][cat_idx, bas_idx] / 100
            else: return float("nan")

    def record_before_dealing(self, require_cash_flow: bool = True, require_investment_return: bool = True) -> None:
        """Record asset before dealing (bd).
        """
        t = self.time

        # Aggregate asset cash flow
        if require_cash_flow:
            objs = self._objs
            self.tot_cf = sum_attr(objs, attr_name="cash_flow", on_missing_attr=_ON_MISSING_ATTR)
            self.tdv_tot_cf[t] = self.tot_cf
            if self.categories:
                val_dict = sum_attr_by_group(objs, attr_name="cash_flow", group_by=self.category_attr_name,
                                             group_keys=self.categories, on_missing_attr=_ON_MISSING_ATTR)
                self.cat_cf = np.array([val_dict.get(cat, 0.0) for cat in self.categories])
                self.tdv_cat_cf[t] = self.cat_cf

        # Aggregate asset value and asset cash flow
        self._sum_report_values("bd")

        if not require_investment_return:
            return

        # Calculate reported investment return
        if self.report_bases:
            income = np.array([self.tot_cf] * len(self.report_bases))  # scalar -> (bases, )
            ret, ror = self._compute_investment_return(prev_val=self.tot_rv_op, income=income, curr_val=self.tot_rv_bd)
            self.tot_ret_bd, self.tot_ror_bd = ret, ror
            self.tdv_tot_ret_bd[t] = ret
            self.tdv_tot_ror_pc_bd[t] = ror * 100

        if self.categories and self.report_bases:
            n_cat = len(self.categories)
            n_bas = len(self.report_bases)
            income = np.array([[self.cat_cf[i]] * n_bas for i in range(n_cat)])  # (categories, ) -> (categories, bases)
            ret, ror = self._compute_investment_return(prev_val=self.cat_rv_op, income=income, curr_val=self.cat_rv_bd)
            self.cat_ret_bd, self.cat_ror_bd = ret, ror
            self.tdv_cat_ret_bd[t] = ret
            self.tdv_cat_ror_pc_bd[t] = ror * 100

    def record_after_dealing(self, require_investment_return: bool = True) -> None:
        """Record asset after dealing (ad).
        """
        t = self.time
        # Aggregate asset value
        self._sum_report_values("ad")

        if not require_investment_return:
            return

        # Calculate reported investment return
        if self.report_bases:
            income = np.array([self.tot_cf + self.tot_mv_bd - self.tot_mv_ad] * len(self.report_bases))  # scalar -> (bases, )
            ret, ror = self._compute_investment_return(prev_val=self.tot_rv_op, income=income, curr_val=self.tot_rv_ad)
            self.tot_ret_ad, self.tot_ror_ad = ret, ror
            self.tdv_tot_ret_ad[t] = ret
            self.tdv_tot_ror_pc_ad[t] = ror * 100

        if self.categories and self.report_bases:
            n_cat = len(self.categories)
            n_bas = len(self.report_bases)
            income = np.array([[self.cat_cf[i] + self.cat_mv_bd[i] - self.cat_mv_ad[i]] * n_bas
                               for i in range(n_cat)])  # (categories, ) -> (categories, bases)
            ret, ror = self._compute_investment_return(prev_val=self.cat_rv_op, income=income, curr_val=self.cat_rv_ad)
            self.cat_ret_ad, self.cat_ror_ad = ret, ror
            self.tdv_cat_ret_ad[t] = ret
            self.tdv_cat_ror_pc_ad[t] = ror * 100

    def _sum_report_values(self, when: Literal["bd", "ad"]) -> None:
        """Aggregate values from all assets in the fund.

        Args:
            when (str): Timing of aggregation (bd/ad = before/after dealing).

        Raises:
            ValueError: If an asset is not rolled or updated for the current period, or if timing is invalid.
        """
        t = self.time

        # 1. always calculate total asset market value
        objs = self._objs
        tot_mv = sum_attr(objs, attr_name="market_value", on_missing_attr=_ON_MISSING_ATTR)
        if when == "bd":
            self.tot_mv_bd, self.tdv_tot_mv_bd[t] = tot_mv, tot_mv
        elif when == "ad":
            self.tot_mv_ad, self.tdv_tot_mv_ad[t] = tot_mv, tot_mv
        else:
            raise ValueError(f"Unexpected when: {when}, expecting ('bd', 'ad').")

        # 2. category asset market value, shape = (categories, )
        if self.category_attr_name:
            val_dict = sum_attr_by_group(objs, attr_name="market_value", group_by=self.category_attr_name,
                                         group_keys=self.categories, on_missing_attr=_ON_MISSING_ATTR)
            cat_mv = np.array([val_dict.get(cat, 0.0) for cat in self.categories])
            if when == "bd":
                self.cat_mv_bd, self.tdv_cat_mv_bd[t] = cat_mv, cat_mv
            elif when == "ad":
                self.cat_mv_ad, self.tdv_cat_mv_ad[t] = cat_mv, cat_mv
            else:
                raise ValueError(f"Unexpected when: {when}, expecting ('bd', 'ad').")

        # 3. total asset reported values, shape = (bases, )
        if self.report_bases:
            tot_rv = sum_attr(objs, attr_name=self.report_bases, on_missing_attr=_ON_MISSING_ATTR)
            if when == "bd":
                self.tot_rv_bd, self.tdv_tot_rv_bd[t] = tot_rv, tot_rv
            elif when == "ad":
                self.tot_rv_ad, self.tdv_tot_rv_ad[t] = tot_rv, tot_rv
            else:
                raise ValueError(f"Unexpected when: {when}, expecting ('bd', 'ad').")

        # 4. category asset reported values, shape = (categories, bases)
        if self.report_bases and self.categories:
            val_dict = sum_attr_by_group(objs, attr_name=self.report_bases, group_by=self.category_attr_name,
                                         group_keys=self.categories, on_missing_attr=_ON_MISSING_ATTR)
            cat_rv = np.array([val_dict.get(cat, np.zeros(len(self.report_bases))) for cat in self.categories])
            if when == "bd":
                self.cat_rv_bd, self.tdv_cat_rv_bd[t] = cat_rv, cat_rv
            elif when == "ad":
                self.cat_rv_ad, self.tdv_cat_rv_ad[t] = cat_rv, cat_rv
            else:
                raise ValueError(f"Unexpected when: {when}, expecting ('bd', 'ad').")

    def _on_time_change(self) -> None:
        self.tot_mv_op = self.tot_mv_ad
        self.cat_mv_op = self.cat_mv_ad
        self.tot_rv_op = self.tot_rv_ad
        self.cat_rv_op = self.cat_rv_ad

    @staticmethod
    def _compute_investment_return(prev_val: np.ndarray, income: np.ndarray, curr_val: np.ndarray,
                                   ) -> tuple[np.ndarray, np.ndarray]:
        """Calculate investment return and rate of return element-wise."""
        ret = curr_val + income - prev_val
        ror = np.zeros_like(ret, dtype=np.result_type(ret, float))
        mask = (ret != 0) & (prev_val != 0)
        ror[mask] = ret[mask] / prev_val[mask]
        return ret, ror

    def record_before_rebalance(self, total_size: float) -> None:
        t = self.time
        self.total_size = total_size
        self.tdv_tot_size[t] = total_size
        asset_by_group: dict[str, list[BaseAsset]] = self._make_assets_by_group()
        for key, assets in asset_by_group.items():
            group_idx: int | None = self.allocation_group_keys.index(key) if key in self.allocation_group_keys else None
            if group_idx is not None:
                size = sum(getattr(obj, self.size_measure_name, 0.0) for obj in assets)
                self.tdv_size_bd[t][group_idx] = size
                self.tdv_wgt_pc_bd[t][group_idx] = size / self.total_size * 100

    def record_after_rebalance(self) -> None:
        t = self.time
        asset_by_group: dict[str, list[BaseAsset]] = self._make_assets_by_group()
        for key, assets in asset_by_group.items():
            group_idx: int | None = self.allocation_group_keys.index(key) if key in self.allocation_group_keys else None
            if group_idx is not None:
                size = sum(getattr(obj, self.size_measure_name, 0.0) for obj in assets)
                self.tdv_size_ad[t][group_idx] = size
                self.tdv_wgt_pc_ad[t][group_idx] = size / self.total_size * 100

    def _make_assets_by_group(self) -> dict[str, list[BaseAsset]]:
        group_by = self.allocation_group_attr_name
        res: dict[str, list[BaseAsset]] = {key: [] for key in self.allocation_group_keys}
        for obj in (self._objs or []):
            key: str | None = getattr(obj, group_by, None)
            if key is not None and key in res:
                res[key].append(obj)
        return res


@time_synchronized("model_engine")
class LiabilityRecorder:
    """Performs aggregation and performance calculations for a fund.

    Computes liability aggregates, investment returns, and
    stores time-dimensioned arrays for reporting by class and total.

    Attributes:

    """
    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`

    __slots__ = ('__weakref__', 'time', 'period', '_lc', '_objs',
                 'tot_cf', 'output_attrs_bd', 'output_attrs_ad',
                 'tdv_tot_cf', 'tdv_tot_attrs_bd', 'tdv_tot_attrs_ad',)

    def __init__(
        self,
        *,
        name: str,
        model_engine: ProjModelEngine | None = None,
        liabilities: list[BaseLiability],
        output_attrs_bd: list[str] | tuple[str, ...],
        output_attrs_ad: list[str] | tuple[str, ...],
    ):
        self._objs: list[BaseLiability] = liabilities
        self.output_attrs_bd: list[str] | tuple[str, ...] = output_attrs_bd
        self.output_attrs_ad: list[str] | tuple[str, ...] = output_attrs_ad
        self.tot_cf: float = float("nan")

        # Initialize time-dimensioned variables for output
        create_tdv = lambda x: make_proj_variable(x, model_engine=model_engine, owner=name, tag='fund')
        self.tdv_tot_cf: TDimVariable = create_tdv("totliab_cash_flow")
        self.tdv_tot_attrs_bd: list[TDimVariable] = [
            create_tdv(f"totliab_{name}") for name in self.output_attrs_bd]
        self.tdv_tot_attrs_ad: list[TDimVariable] = [
            create_tdv(f"totliab_{name}") for name in self.output_attrs_ad]

    @property
    def total_cash_flow(self) -> float:
        return self.tot_cf

    def record_before_dealing(self, require_cash_flow: bool = True) -> None:
        """Record liability before dealing (bd).
        """
        t = self.time

        # Aggregate liability cash flow
        if require_cash_flow:
            self.tot_cf = sum(obj.cash_flow for obj in self._objs)
            self.tdv_tot_cf[t] = self.tot_cf

        # Aggregate liability value
        self._sum_attrs("bd")

    def record_after_dealing(self) -> None:
        """Process liability values and cash flows after dealing (ad).
        """
        self._sum_attrs("ad")

    def _sum_attrs(self, when: Literal["bd", "ad"]) -> None:
        """Aggregate values from all liabilities in the fund.

        Args:
            when (str): Timing of aggregation (bd/ad = before/after dealing).

        """
        if when == "bd":
            pairs = zip(self.output_attrs_bd, self.tdv_tot_attrs_bd)
        elif when == "ad":
            pairs = zip(self.output_attrs_ad, self.tdv_tot_attrs_ad)
        else:
            raise ValueError(f"Unexpected when: {when}, expecting ('bd', 'ad').")

        t = self.time
        objs = self._objs
        for attr_name, tdv in pairs:
            tdv[t] = sum(getattr(obj, attr_name, 0) for obj in objs)

    def _on_time_change(self) -> None:
        pass


@time_synchronized("model_engine")
class OtherRecorder:
    """Records unallocated cash balance and registered account-level cash-flow kinds."""
    time: int           # for type hint only, will be injected by decorator `time_synchronized`
    period: pd.Period   # for type hint only, will be injected by decorator `time_synchronized`

    __slots__ = ('__weakref__', 'time', 'period', '_lc', 'name', 'other_cash_flow_dict',
                 'tdv_unalloc_cash', 'tdv_other_cash_flow_dict')

    def __init__(self, *, name: str, model_engine: ProjModelEngine | None = None,
                 other_cash_flow_kinds: list[str] | tuple[str, ...]):
        self.other_cash_flow_dict: dict[str, float] = {kind: 0.0 for kind in other_cash_flow_kinds}
        # Initialize time-dimensioned variables for output
        create_tdv = lambda x: make_proj_variable(x, model_engine=model_engine, owner=name, tag='fund')
        self.tdv_other_cash_flow_dict: dict[str, TDimVariable] = {
            kind: create_tdv(kind) for kind in other_cash_flow_kinds
        }
        self.tdv_unalloc_cash: TDimArrayVariable = make_proj_variable(
            "unallocated_cash", model_engine=model_engine, owner=name, tag='fund', dims=[("bd", "ad", "eop")])

    def record_unalloc_cash(self, value: float, when: Literal["bd", "ad", "eop"]) -> None:
        tup = ("bd", "ad", "eop")
        if when not in tup:
            return
        index = tup.index(when)
        self.tdv_unalloc_cash[self.time][index] = value

    def record_other_cash_flow(self, kind: str, amount: float) -> None:
        if kind in self.other_cash_flow_dict:
            self.other_cash_flow_dict[kind] += amount
            self.tdv_other_cash_flow_dict[kind][self.time] += amount

    def get_other_cash_flow(self, kind: str) -> float:
        return self.other_cash_flow_dict.get(kind, float("nan"))
