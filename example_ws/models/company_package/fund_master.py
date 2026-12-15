import pandas as pd
import warnings
from typing import Literal, Self

from vates import ProjModelEngine, time_synchronized
from vates.alm import FundConstituents, rebalance_assets, BaseAsset, Cash, Bond

from .asset_master import AssetMaster
from .econ_master import EconMaster
from .liability import build_liabilities
from ._fund_recorder import AssetRecorder, LiabilityRecorder, OtherRecorder


type LiteralStrategy = Literal["NO_TRADE", "BUY_HOLD", "BUY_SELL", "RESIDUAL"]


@time_synchronized("model_engine")
class Fund:

    time: int
    period: pd.Period
    asset_rec: AssetRecorder
    liability_rec: LiabilityRecorder
    other_rec: OtherRecorder

    def __init__(self, fund_id: str, *, model_engine: ProjModelEngine, fund_size_kind: str, asset_size_measure_name: str,
                 rebalance_frequency: int, allocation_group_strategies: dict[str, LiteralStrategy],
                 is_shareholder_fund: bool = False):
        self.fund_id: str = fund_id
        self.model_engine: ProjModelEngine = model_engine
        self.fund_size_kind: str = fund_size_kind
        self.asset_size_measure_name: str = asset_size_measure_name
        self.rebalance_frequency: int = rebalance_frequency
        self.allocation_group_strategies: dict[str, LiteralStrategy] = allocation_group_strategies
        self.is_shareholder_fund: bool = is_shareholder_fund
        self.constituents: FundConstituents = FundConstituents()
        self._primary_cash_asset: Cash | None = None

    def build_recorders(
        self,
        asset_report_bases: list[str] | tuple[str, ...] = (),
        asset_categories: list[str] | tuple[str, ...] = (),
        output_liability_attrs_bd: list[str] | tuple[str, ...] = (),
        output_liability_attrs_ad: list[str] | tuple[str, ...] = (),
        other_cash_flow_kinds: list[str] | tuple[str, ...] = ("proceeds_transfer",),
    ) -> None:
        self.asset_rec: AssetRecorder = AssetRecorder(
            name=self.fund_id, model_engine=self.model_engine, assets=self.constituents.assets,
            report_bases=asset_report_bases, category_attr_name="category", categories=asset_categories,
            size_measure_name=self.asset_size_measure_name, allocation_group_attr_name="allocation_group",
            allocation_group_keys=list(self.allocation_group_strategies.keys()))
        self.liability_rec: LiabilityRecorder = LiabilityRecorder(
            name=self.fund_id, model_engine=self.model_engine, liabilities=self.constituents.liabilities,
            output_attrs_bd=output_liability_attrs_bd, output_attrs_ad=output_liability_attrs_ad)
        self.other_rec: OtherRecorder = OtherRecorder(
            name=self.fund_id, model_engine=self.model_engine, other_cash_flow_kinds=other_cash_flow_kinds)

    def add_asset_from_df(self, df_dict: dict, econ_master: EconMaster) -> None:
        assets = AssetMaster.existing_from_df(model_engine=self.model_engine, fund_id=self.fund_id, df_dict=df_dict,
                                              econ_master=econ_master,).all
        self.constituents.add_asset(assets)

    def add_liability_from_df(self, df: pd.DataFrame, epl_df: pd.DataFrame, currencies: list) -> None:
        if self.is_shareholder_fund:
            return
        liabilities = build_liabilities(model_engine=self.model_engine, fund_id=self.fund_id, df=df, epl_df=epl_df,
                                        currencies=currencies)
        self.constituents.add_liability(liabilities)

    def _get_primary_cash_asset(self) -> Cash | None:
        if self._primary_cash_asset is None or not self._primary_cash_asset.is_alive("eop"):
            self._primary_cash_asset = None
            for asset in self.constituents.assets:
                if isinstance(asset, Cash) and asset.is_alive("eop"):
                    self._primary_cash_asset = asset
                    break
            if self._primary_cash_asset is None:
                warnings.warn(f"No cash available in existing assets.")
        return self._primary_cash_asset

    @property
    def _is_rebalance(self) -> bool:
        """bool: True if rebalance is required, False otherwise."""
        freq = self.rebalance_frequency
        if freq in (1, 2, 4, 12):
            return self.period.month % (12 / freq) == 0
        raise ValueError(f"'{self.fund_id}': invalid fund rebalance frequency {freq}, expected (1, 2, 4, 12).")

    @property
    def total_size(self) -> float:
        constituents = self.constituents
        kind = self.fund_size_kind.upper()
        if kind == "FUND":
            return constituents.get_asset_attr(self.asset_size_measure_name) + constituents.unallocated_cash.balance
        elif kind == "MATH_RES":
            return constituents.get_liability_attr("math_res_if")
        elif kind == "SURR_VALUE":
            return constituents.get_liability_attr("surr_val_if")
        elif kind == "ACCT_VALUE":
            return constituents.get_liability_attr("acct_val_if")
        elif kind == "ASSET_SHARE":
            return constituents.get_liability_attr("asset_share_if_bd")
        elif kind == "MAX_AS_MATH":
            return max(constituents.get_liability_attr("asset_share_if_bd"), constituents.get_liability_attr("math_res_if"))
        elif kind == "MAX_AS_CSV":
            return max(constituents.get_liability_attr("asset_share_if_bd"), constituents.get_liability_attr("surr_val_if"))
        else:
            raise ValueError(f"'{self.fund_id}': invalid {kind=}.")

    def rebalance(self, profile_assets_df_dict: dict, econ_master: EconMaster, asset_mix_df: pd.DataFrame):
        fund_id = self.fund_id
        period = self.period
        constituents = self.constituents
        self.other_rec.record_unalloc_cash(self.constituents.unallocated_cash.balance, "bd")

        if self._is_rebalance:
            total_size = self.total_size
            min_size_tol = 0.0001
            if total_size < 0.0:
                warnings.warn(f'{period} {fund_id}: negative fund size ({total_size:.2f}) will be treated as '
                              f'zero, and all existing assets will be sold to rebalance.')
                total_size = max(total_size, min_size_tol)
            total_size = -max(total_size, min_size_tol) if total_size < 0.0 else max(total_size, min_size_tol)  # to prevent ZeroDivisionError
            self.asset_rec.record_before_rebalance(total_size=total_size)
            target_amounts = self._decide_allocations(asset_mix_df=asset_mix_df)
            keys = list(self.allocation_group_strategies.keys())
            existing_assets_by_group = self.make_assets_by_group(assets=constituents.assets, group_keys=keys,
                                                                 group_by="allocation_group")
            profile_assets = AssetMaster.profile_from_df(profile_assets_df_dict, model_engine=self.model_engine,
                                                         econ_master=econ_master, fund_id=fund_id).all
            profile_assets_by_group = self.make_assets_by_group(assets=profile_assets, group_keys=keys,
                                                                group_by="allocation_group")
            proceeds = 0.0
            for key in keys:
                bucket = rebalance_assets(name=key, measure_name=self.asset_size_measure_name,
                                          target_amount=target_amounts[key],
                                          existing_assets=existing_assets_by_group.get(key, None),
                                          profile_assets=profile_assets_by_group.get(key, None))
                if bucket.new_assets:
                    constituents.assets.extend(bucket.new_assets)
                proceeds += bucket.proceeds
            constituents.adjust_unallocated_cash_balance(proceeds)
            self.asset_rec.record_after_rebalance()

        else:
            cash = self._get_primary_cash_asset()
            if cash is not None:
                amount = self.constituents.unallocated_cash.balance
                cash.adjust_nominal(amount)
                self.constituents.adjust_unallocated_cash_balance(-amount)

        self.other_rec.record_unalloc_cash(self.constituents.unallocated_cash.balance, "ad")
        self.asset_rec.record_after_dealing()

        inv_ret_ad = self.asset_rec.report_ad(kind="rate_of_return", basis="FAV")
        for obj in constituents.liabilities:
            if hasattr(obj, "finalize_period"):
                obj.finalize_period(obj, inv_ret_ad=inv_ret_ad)
        self.liability_rec.record_after_dealing()

    def _decide_allocations(self, asset_mix_df: pd.DataFrame) -> dict[str, float]:
        measure_name = self.asset_size_measure_name
        total_size = self.total_size
        group_strategies = self.allocation_group_strategies
        weight_triplet_dict = self._build_weight_triplet_from_df(asset_mix_df)
        existing_assets_by_group: dict[str, list[BaseAsset]] = self.make_assets_by_group(
            assets=self.constituents.assets, group_by="allocation_group",
            group_keys=list(self.allocation_group_strategies.keys()))
        residual_amount: float = total_size
        residual_key: str | None = None
        target_amounts: dict[str, float] = {}
        for key, strategy in group_strategies.items():
            wgt_triplet = weight_triplet_dict.get(key, (0.0, 0.0, 0.0))
            size_triplet = total_size * wgt_triplet[0], total_size * wgt_triplet[1], total_size * wgt_triplet[2]
            existing_assets: list[BaseAsset] = existing_assets_by_group.get(key, [])
            current_amount = sum(getattr(obj, measure_name, 0.0) for obj in existing_assets)

            if strategy == "NO_TRADE":
                target_amount = current_amount
            elif strategy == "BUY_HOLD":
                if current_amount < size_triplet[0]:
                    target_amount = size_triplet[1]
                else:
                    target_amount = current_amount
            elif strategy == "BUY_SELL":
                if size_triplet[0] <= current_amount <= size_triplet[2]:
                    target_amount = current_amount
                else:
                    target_amount = size_triplet[1]
            else:  # RESIDUAL
                if residual_key is not None:
                    raise ValueError(f"More than one residual groups: '{residual_key}', '{key}'.")
                residual_key = key
                continue
            target_amounts[key] = target_amount
            residual_amount -= target_amount

        if residual_key is None:
            if abs(residual_amount) > 1e-8:
                raise ValueError(f"No residual group.")
        else:
            target_amounts[residual_key] = residual_amount

        return target_amounts

    def _build_weight_triplet_from_df(self, df: pd.DataFrame, /) -> dict[str, tuple[float, float, float]]:
        """
        Build a dictionary of target allocations for a fund from a DataFrame.

        Args:
            df (pd.DataFrame): DataFrame containing allocation data.

        Returns:
            dict[str, tuple[float, float, float]]: Mapping of allocation group to
                a three-element tuple (lower, target, upper) of weights.
        """
        df: pd.DataFrame = df.copy()
        df = df.loc[(df["fund_id"] == self.fund_id)]
        date_col = str(self.period.year * 100 + self.period.month)
        weight_triplet: dict[str, tuple[float, float, float]] = {}
        for _, row in df.iterrows():
            key = row["allocation_group"]
            target = row[date_col] / 100
            lower = target - abs(row["allow_downward_drift_pc"]) / 100
            upper = target + row["allow_upward_drift_pc"] / 100
            weight_triplet[key] = lower, target, upper
        return weight_triplet

    @classmethod
    def make_assets_by_group(cls, assets: list[BaseAsset], group_by: str, group_keys: list[str]
                             ) -> dict[str, list[BaseAsset]]:
        assets_by_group: dict[str, list[BaseAsset]] = {key: [] for key in group_keys}
        for obj in assets:
            key: str | None = getattr(obj, group_by, None)
            if key is not None and key in assets_by_group:
                assets_by_group[key].append(obj)
        return assets_by_group

    def record_on_start(self) -> None:
        self.asset_rec.record_before_dealing(require_cash_flow=False, require_investment_return=False)
        self.asset_rec.record_after_dealing(require_investment_return=False)
        self.liability_rec.record_before_dealing(require_cash_flow=False)
        self.liability_rec.record_after_dealing()

    def record_unallocated_cash(self, when: Literal["bd", "ad", "eop"]):
        """Record the unallocated-cash balance at the specified projection phase.

        Args:
            when (Literal["bd", "ad", "eop"]): Before dealing, after dealing, or end of period.
        """
        self.other_rec.record_unalloc_cash(self.constituents.unallocated_cash_balance, when)

    def asset_roll_forward(self, econ_master: EconMaster, is_update_bond_mv_price: bool = True) -> None:
        for obj in self.constituents.assets:
            if isinstance(obj, Cash):
                if obj.nominal >= 0:
                    ret_id = getattr(obj, "positive_cash_balance_ret_id")
                else:
                    ret_id = getattr(obj, "negative_cash_balance_ret_id")
                ret = (1 + econ_master.econ_asm[ret_id]) ** (1 / 12) - 1
                obj.roll_forward(interest_rate=ret)
            elif isinstance(obj, Bond) and not is_update_bond_mv_price:
                mv_price = obj._market_price
                obj.roll_forward()
                obj._market_price = mv_price  # hack
                obj.tdv_market_value_bd[self.time] = mv_price * obj.qty
                obj.tdv_market_value_ad[self.time] = mv_price * obj.qty
            else:
                obj.roll_forward()
        self.asset_rec.record_before_dealing()
        self.constituents.adjust_unallocated_cash_balance(self.asset_rec.total_cash_flow)

    def asset_control(self):
        for obj in self.constituents.assets:
            obj.validate()

    def liability_roll_forward(self) -> None:
        inv_ret_bd = self.asset_rec.report_bd(kind="rate_of_return", basis="FAV")
        as_cf_ret = 0  # specify the rate
        for obj in self.constituents.liabilities:
            obj.roll_forward(inv_ret_bd=inv_ret_bd, as_cf_ret=as_cf_ret)
        self.liability_rec.record_before_dealing()
        self.constituents.adjust_unallocated_cash_balance(self.liability_rec.total_cash_flow)

    def transfer_out_unallocated_cash(self, to_fund: Self | None = None) -> None:
        amount = self.constituents.unallocated_cash_balance
        self.constituents.adjust_unallocated_cash_balance(-amount)
        self.other_rec.record_other_cash_flow("proceeds_transfer", -amount)
        if to_fund is not None:
            to_fund.constituents.adjust_unallocated_cash_balance(amount)
            to_fund.other_rec.record_other_cash_flow("proceeds_transfer", amount)

    @property
    def asset_cash_flow(self) -> float:
        return self.asset_rec.total_cash_flow

    @property
    def liability_cash_flow(self) -> float:
        return self.liability_rec.total_cash_flow


class FundMaster:

    def __init__(self):
        self.ph_funds: list[Fund] = []
        self.sh_fund: Fund | None = None

    def add_fund(self, fund: Fund) -> None:
        if fund in self.funds:
            return
        if not fund.is_shareholder_fund:
            self.ph_funds.append(fund)
        elif self.sh_fund is None:
            self.sh_fund = fund
        else:
            raise ValueError(f"Duplicated shareholder fund: '{self.sh_fund.fund_id}', ''{fund.fund_id}'.'")

    @property
    def funds(self) -> list[Fund]:
        return self.ph_funds if self.sh_fund is None else (self.ph_funds + [self.sh_fund])

    @classmethod
    def from_df(cls, df: pd.DataFrame, *, model_engine: ProjModelEngine, allocation_groups_df: pd.DataFrame) -> Self:
        fund_master = cls()
        for idx, row in df.iterrows():
            fund_id = str(idx)
            fund = Fund(
                fund_id=fund_id,
                model_engine=model_engine,
                fund_size_kind=str(row["fund_size_kind"]).upper(),
                asset_size_measure_name=str(row["asset_size_measure_name"]).upper(),
                rebalance_frequency=row["fund_rebalance_freq"],
                allocation_group_strategies=cls._make_allocation_strategies_from_df(allocation_groups_df, fund_id),
                is_shareholder_fund=row["fund_type"].lower() in ('sh', 'shf', 'shareholder'))
            fund.build_recorders(
                asset_categories=str(row["asset_categories"]).split(';'),
                asset_report_bases=str(row["asset_report_bases"]).split(';'),
                output_liability_attrs_bd=str(row["output_liab_vars_bd"]).split(';') if row["output_liab_vars_bd"] != 'none' else (),
                output_liability_attrs_ad=str(row["output_liab_vars_ad"]).split(';') if row["output_liab_vars_ad"] != 'none' else ())
            fund_master.add_fund(fund)
        return fund_master

    @classmethod
    def _make_allocation_strategies_from_df(cls, df: pd.DataFrame, fund_id: str) -> dict[str, LiteralStrategy]:
        df = df.loc[(df["fund_id"] == fund_id)]
        return {row["allocation_group"]: row["strategy"] for _, row in df.iterrows()}
