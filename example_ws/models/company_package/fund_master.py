import pandas as pd
import warnings
from dataclasses import dataclass
from typing import Literal, Self

from vates import ProjModelEngine, time_synchronized
from vates.alm import FundAccount, Rebalancer, BaseAsset, Cash, Bond

from .asset_master import AssetMaster
from .econ_master import EconMaster
from .liability import build_liabilities


# @dataclass
# class FundRebalanceParams:
#     """Parameters for fund rebalance.
#
#     Attributes:
#         size_kind (str): Fund size kind (e.g. FUND, MATH_RES, ASSET_SHARE).
#         size_basis (str): The basis for assets to match the fund size (e.g. FAV)
#         rebalance_freq (int): Rebalance frequency (1=A, 2=H, 4=Q, 12=M, 0=No).
#         group_strategies (dict[str, Literal["NO_TRADE", "BUY_HOLD", "BUY_SELL", "RESIDUAL"]]): Strategy of each group.
#     """
#     size_kind: str
#     size_basis: str
#     rebalance_freq: int
#     group_strategies: dict[str, Literal["NO_TRADE", "BUY_HOLD", "BUY_SELL", "RESIDUAL"]]
#     rebalancer: Rebalancer


@time_synchronized("model_engine")
class Fund:

    time: int
    period: pd.Period
    asset_category_attr_name = "category"
    account: FundAccount
    rebalancer: Rebalancer
    invest_group_attr_name: str = "allocation_group"
    invest_group_strategies: dict[str, Literal["NO_TRADE", "BUY_HOLD", "BUY_SELL", "RESIDUAL"]]

    def __init__(self, fund_id: str, *, model_engine: ProjModelEngine, size_kind: str, size_basis: str,
                 rebalance_frequency: int, is_shareholder_fund: bool = False):
        self.fund_id: str = fund_id
        self.model_engine: ProjModelEngine = model_engine
        self.size_kind: str = size_kind
        self.size_basis: str = size_basis
        self.rebalance_frequency: int = rebalance_frequency
        self.is_shareholder_fund: bool = is_shareholder_fund

    def build_account(
        self,
        asset_report_bases: list[str] | tuple[str, ...] = (),
        asset_categories: list[str] | tuple[str, ...] = (),
        output_liability_attrs_bd: list[str] | tuple[str, ...] = (),
        output_liability_attrs_ad: list[str] | tuple[str, ...] = (),
        other_cash_flow_kinds: list[str] | tuple[str, ...] = ("proceeds_transfer",),
    ) -> None:
        self.account = FundAccount(
            fund_id=self.fund_id,
            model_engine=self.model_engine,
            asset_categories=asset_categories,
            asset_category_attr_name=self.asset_category_attr_name,
            asset_report_bases=asset_report_bases,
            output_liability_attrs_bd=output_liability_attrs_bd,
            output_liability_attrs_ad=output_liability_attrs_ad,
            other_cash_flow_kinds=other_cash_flow_kinds,
        )

    def build_rebalancer_from_df(self, df: pd.DataFrame, /) -> None:
        df: pd.DataFrame = df.copy()
        df = df.loc[(df["fund_id"] == self.fund_id)]
        self.invest_group_strategies: dict[str, Literal["NO_TRADE", "BUY_HOLD", "BUY_SELL", "RESIDUAL"]] = {}
        for idx, row in df.iterrows():
            name = row["allocation_group"]
            if name in self.invest_group_strategies:
                raise KeyError(f"'{self.fund_id}': duplicate 'allocation_group': '{name}'.")
            self.invest_group_strategies[name] = row["strategy"]
        self.rebalancer: Rebalancer = Rebalancer(name=self.fund_id, model_engine=self.model_engine,
                                                 size_bases=[self.size_basis],
                                                 invest_group_attr_name=self.invest_group_attr_name,
                                                 invest_group_keys=list(self.invest_group_strategies.keys()))

    def add_asset_from_df(self, df_dict: dict, econ_master: EconMaster) -> None:
        assets = AssetMaster.existing_from_df(model_engine=self.model_engine, fund_id=self.fund_id, df_dict=df_dict,
                                              econ_master=econ_master,).all
        self.account.add_asset(assets)

    def add_liability_from_df(self, df: pd.DataFrame, epl_df: pd.DataFrame, currencies: list) -> None:
        if self.is_shareholder_fund:
            return
        liabilities = build_liabilities(model_engine=self.model_engine, fund_id=self.fund_id, df=df, epl_df=epl_df,
                                        currencies=currencies)
        self.account.add_liability(liabilities)

    @property
    def _is_rebalance(self) -> bool:
        """bool: True if rebalance is required, False otherwise."""
        freq = self.rebalance_frequency
        if freq in (1, 2, 4, 12):
            return self.period.month % (12 / freq) == 0
        raise ValueError(f"'{self.fund_id}': invalid fund rebalance frequency {freq}, expected (1, 2, 4, 12).")

    @property
    def total_size(self) -> float:
        account = self.account
        kind = self.size_kind.upper()
        if kind == "FUND":
            return account.get_asset_attr(self.size_basis) + account.unallocated_cash_balance
        elif kind == "MATH_RES":
            return account.get_liability_attr("math_res_if")
        elif kind == "SURR_VALUE":
            return account.get_liability_attr("surr_val_if")
        elif kind == "ACCT_VALUE":
            return account.get_liability_attr("acct_val_if")
        elif kind == "ASSET_SHARE":
            return account.get_liability_attr("asset_share_if_bd")
        elif kind == "MAX_AS_MATH":
            return max(account.get_liability_attr("asset_share_if_bd"), account.get_liability_attr("math_res_if"))
        elif kind == "MAX_AS_CSV":
            return max(account.get_liability_attr("asset_share_if_bd"), account.get_liability_attr("surr_val_if"))
        else:
            raise ValueError(f"'{self.fund_id}': invalid {kind=}.")

    def rebalance(self, profile_assets_df_dict: dict, econ_master: EconMaster, asset_mix_df: pd.DataFrame):
        fund_id = self.fund_id
        period = self.period
        account = self.account
        account.record_unallocated_cash("bd")

        if self._is_rebalance:
            size_basis = self.size_basis
            total_size = self.total_size
            group_strategies = self.invest_group_strategies
            min_size_tol = 0.0001
            if total_size < 0.0:
                warnings.warn(f'{period} {fund_id}: negative fund size ({total_size:.2f}) will be treated as '
                              f'zero, and all existing assets will be sold to rebalance.')
                total_size = max(total_size, min_size_tol)
            total_size = -max(total_size, min_size_tol) if total_size < 0.0 else max(total_size, min_size_tol)  # to prevent ZeroDivisionError

            weight_triplet_dict = self._build_weight_triplet_from_df(asset_mix_df)
            exist_assets_dict: dict[str, list[BaseAsset]] = self._invest_group_assets_dict
            residual_size: float = total_size
            residual_key: str | None = None
            target_size_dict: dict[str, tuple[str, float]] = {}
            for key, strategy in group_strategies.items():
                wgt_triplet = weight_triplet_dict.get(key, (0.0, 0.0, 0.0))
                size_triplet = total_size * wgt_triplet[0], total_size * wgt_triplet[1], total_size * wgt_triplet[2]
                e_assets: list[BaseAsset] = exist_assets_dict.get(key, [])
                e_size = sum(getattr(obj, size_basis, 0.0) for obj in e_assets)

                if strategy == "NO_TRADE":
                    target_size = e_size
                elif strategy == "BUY_HOLD":
                    if e_size < size_triplet[0]:
                        target_size = size_triplet[1]
                    else:
                        target_size = e_size
                elif strategy == "BUY_SELL":
                    if size_triplet[0] <= e_size <= size_triplet[2]:
                        target_size = e_size
                    else:
                        target_size = size_triplet[1]
                else:  # RESIDUAL
                    if residual_key is not None:
                        raise ValueError(f"More than one residual groups: '{residual_key}', '{key}'.")
                    residual_key = key
                    continue
                target_size_dict[key] = (size_basis, target_size)
                residual_size -= target_size

            if residual_key is None:
                if abs(residual_size) > 1e-8:
                    raise ValueError(f"No residual group.")
            else:
                target_size_dict[residual_key] = (size_basis, residual_size)

            profile_assets = AssetMaster.profile_from_df(profile_assets_df_dict, model_engine=self.model_engine,
                                                         econ_master=econ_master, fund_id=fund_id).all

            _ = self.rebalancer.rebalance(
                exist_assets=account.assets,
                unallocated_cash=account.unallocated_cash,
                profile_assets=profile_assets,
                target_size_dict=target_size_dict,
                total_size_dict={size_basis: total_size},
            )

        else:
            account.invest_unallocated_cash()

        for asset in account.assets:
            asset.close_dealing()

        account.record_unallocated_cash("ad")
        account.record_after_dealing(kind="asset")

        inv_ret_ad = account.report_rate_of_return_ad("FAV")
        for obj in account.liabilities:
            obj.close_dealing(inv_ret_ad=inv_ret_ad)
        account.record_after_dealing(kind="liability")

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

    @property
    def _invest_group_assets_dict(self) -> dict[str, list[BaseAsset]]:
        keys = list(self.invest_group_strategies.keys())
        res: dict[str, list[BaseAsset]] = {key: [] for key in keys}
        for obj in (self.account.assets or []):
            key: str | None = getattr(obj, self.invest_group_attr_name, None)
            if key is not None and key in res:
                res[key].append(obj)
        return res

    def record_on_start(self) -> None:
        self.account.record_on_start()

    def asset_roll_forward(self, econ_master: EconMaster, is_update_bond_mv_price: bool = True) -> None:
        for obj in self.account.assets:
            if isinstance(obj, Cash):
                if obj.nominal >= 0:
                    ret_id = getattr(obj, "positive_cash_balance_ret_id")
                else:
                    ret_id = getattr(obj, "negative_cash_balance_ret_id")
                ret = (1 + econ_master.econ_asm[ret_id]) ** (1 / 12) - 1
                obj.roll_forward(rate_of_return=ret)
            elif isinstance(obj, Bond) and not is_update_bond_mv_price:
                mv_price = obj._mv_price_dirty
                obj.roll_forward()
                obj._mv_price_dirty = mv_price
            else:
                obj.roll_forward()
        self.account.record_before_dealing(kind="asset")

    def liability_roll_forward(self) -> None:
        inv_ret_bd = self.account.report_rate_of_return_bd("FAV")
        as_cf_ret = 0  # specify the rate
        for obj in self.account.liabilities:
            obj.roll_forward(inv_ret_bd=inv_ret_bd, as_cf_ret=as_cf_ret)
        self.account.record_before_dealing(kind="liability")

    def transfer_out_unallocated_cash(self, to_fund: Self | None = None) -> None:
        amount = self.account.unallocated_cash_balance
        self.account.apply_other_cash_flow(-amount, kind="proceeds_transfer")
        if to_fund is not None:
            to_fund.account.apply_other_cash_flow(amount, kind="proceeds_transfer")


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
    def from_df(cls, df: pd.DataFrame, *, model_engine: ProjModelEngine, invest_groups_df: pd.DataFrame) -> Self:
        fund_master = cls()
        for idx, row in df.iterrows():
            fund = Fund(
                fund_id=str(idx),
                model_engine=model_engine,
                size_kind=str(row["fund_size_kind"]).upper(),
                size_basis=str(row["asset_size_basis"]).upper(),
                rebalance_frequency=row["fund_rebalance_freq"],
                is_shareholder_fund=row["fund_type"].lower() in ('sh', 'shf', 'shareholder'))
            fund.build_account(
                asset_categories=str(row["asset_categories"]).split(';'),
                asset_report_bases=str(row["asset_report_bases"]).split(';'),
                output_liability_attrs_bd=str(row["output_liab_vars_bd"]).split(';') if row["output_liab_vars_bd"] != 'none' else (),
                output_liability_attrs_ad=str(row["output_liab_vars_ad"]).split(';') if row["output_liab_vars_ad"] != 'none' else ())
            fund.build_rebalancer_from_df(invest_groups_df)
            fund_master.add_fund(fund)
        return fund_master

    # @classmethod
    # def build_group_params_from_df(cls, df: pd.DataFrame, *, fund_id: str
    #                                ) -> dict[str, Literal["NO_TRADE", "BUY_HOLD", "BUY_SELL", "RESIDUAL"]]:
    #     """
    #     Build a dict of allocation params of each group for a fund from a DataFrame.
    #
    #     Args:
    #         df (pd.DataFrame): DataFrame containing rebalance policy parameters.
    #         fund_id (str): Fund the rebalance policy for.
    #
    #     Returns:
    #         dict[str, Literal["NO_TRADE", "BUY_HOLD", "BUY_SELL", "RESIDUAL"]]: Dict of allocation params of each group.
    #     """
    #     params: dict[str, Literal["NO_TRADE", "BUY_HOLD", "BUY_SELL", "RESIDUAL"]] = {}
    #
    #     df_flt: pd.DataFrame = df.copy()
    #     df_flt = df_flt.loc[(df["fund_id"] == fund_id)]
    #
    #     for idx, row in df_flt.iterrows():
    #         name = row["allocation_group"]
    #         if name in params:
    #             raise KeyError(f"Duplicate 'allocation_group': '{name}'; fund '{fund_id}'.")
    #         params[name] = row["strategy"]
    #
    #     return params


# def _rebalance_this_month(cal_month: int, rebalance_freq: int) -> bool:
#     """
#     Check if asset rebalance is required for this month.
#
#     Args:
#         cal_month (int): Calendar month.
#         rebalance_freq (int): rebalance frequency.
#
#     Returns:
#         bool: True if rebalance is required, False otherwise.
#     """
#     if rebalance_freq not in (0, 1, 2, 4, 12):
#         raise ValueError(f"Invalid fund rebalance frequency {rebalance_freq}.")
#     if rebalance_freq == 0:
#         return False
#     return cal_month % (12 / rebalance_freq) == 0
#
#
# def fund_rebalance(model_engine: ProjModelEngine, fund: FundAccount, rebalance_params: FundRebalanceParams,
#                    assets_df_dict: dict, econ_master: EconMaster, asset_mix_df: pd.DataFrame):
#     fund_id = fund.fund_id
#     period = fund.period
#
#     fund.record_unallocated_cash("bd")
#
#     if _rebalance_this_month(period.month, rebalance_params.rebalance_freq):
#         size_kind = rebalance_params.size_kind.upper()
#         size_basis = rebalance_params.size_basis
#         total_size = get_fund_size(fund, kind=size_kind, basis=size_basis)
#         min_size_tol = 0.0001
#         if total_size < 0.0:
#             warnings.warn(f'{model_engine.period} {fund_id}: negative fund size ({total_size:.2f}) will be treated as '
#                           f'zero, and all existing assets will be sold to rebalance.')
#             total_size = max(total_size, min_size_tol)
#         total_size = -max(total_size, min_size_tol) if total_size < 0.0 else max(total_size, min_size_tol)  # to prevent ZeroDivisionError
#
#         weight_triplet_dict = build_weight_triplet_dict(asset_mix_df, fund_id, str(period.year * 100 + period.month))
#
#         keys = list(rebalance_params.group_strategies.keys())
#         exist_assets = fund.assets
#         exist_assets_dict: dict[str, list[BaseAsset]] = _make_assets_dict(exist_assets, keys)
#         residual_size: float = total_size
#         residual_key: str | None = None
#         target_size_dict: dict[str, tuple[str, float]] = {}
#         for key, strategy in rebalance_params.group_strategies.items():
#             wgt_triplet = weight_triplet_dict.get(key, (0.0, 0.0, 0.0))
#             size_triplet = total_size * wgt_triplet[0], total_size * wgt_triplet[1], total_size * wgt_triplet[2]
#             e_assets: list[BaseAsset] = exist_assets_dict.get(key, [])
#             e_size = sum(getattr(obj, size_basis, 0.0) for obj in e_assets)
#
#             if strategy == "NO_TRADE":
#                 target_size = e_size
#             elif strategy == "BUY_HOLD":
#                 if e_size < size_triplet[0]:
#                     target_size = size_triplet[1]
#                 else:
#                     target_size = e_size
#             elif strategy == "BUY_SELL":
#                 if size_triplet[0] <= e_size <= size_triplet[2]:
#                     target_size = e_size
#                 else:
#                     target_size = size_triplet[1]
#             else:  # RESIDUAL
#                 if residual_key is not None:
#                     raise ValueError(f"More than one residual groups: '{residual_key}', '{key}'.")
#                 residual_key = key
#                 continue
#             target_size_dict[key] = (size_basis, target_size)
#             residual_size -= target_size
#
#         if residual_key is None:
#             if abs(residual_size) > 1e-8:
#                 raise ValueError(f"No residual group.")
#         else:
#             target_size_dict[residual_key] = (size_basis, residual_size)
#
#         profile_assets = AssetMaster.profile_from_df(
#             assets_df_dict, model_engine=model_engine, econ_master=econ_master, fund_id=fund_id
#         ).all
#
#         _ = rebalance_params.rebalancer.rebalance(
#             exist_assets=exist_assets,
#             unallocated_cash=fund.unallocated_cash,
#             profile_assets=profile_assets,
#             target_size_dict=target_size_dict,
#             total_size_dict={size_basis: total_size},
#         )
#
#     else:
#         fund.invest_unallocated_cash()
#
#     for asset in fund.assets:
#         asset.close_dealing()
#
#     fund.record_unallocated_cash("ad")
#     fund.record_after_dealing(kind="asset")
#
#
# def get_fund_size(fund: FundAccount, kind: str, *, basis: str) -> float:
#     if kind == "FUND":
#         return fund.get_asset_attr(basis) + fund.unallocated_cash_balance
#     elif kind == "MATH_RES":
#         return fund.get_liability_attr("math_res_if")
#     elif kind == "SURR_VALUE":
#         return fund.get_liability_attr("surr_val_if")
#     elif kind == "ACCT_VALUE":
#         return fund.get_liability_attr("acct_val_if")
#     elif kind == "ASSET_SHARE":
#         return fund.get_liability_attr("asset_share_if_bd")
#     elif kind == "MAX_AS_MATH":
#         return max(fund.get_liability_attr("asset_share_if_bd"), fund.get_liability_attr("math_res_if"))
#     elif kind == "MAX_AS_CSV":
#         return max(fund.get_liability_attr("asset_share_if_bd"), fund.get_liability_attr("surr_val_if"))
#     else:
#         raise ValueError(f"Invalid {kind=}.")
#
#
# def build_weight_triplet_dict(df: pd.DataFrame, fund_id: str, date_col: str
#                               ) -> dict[str, tuple[float, float, float]]:
#     """
#     Build a dictionary of target allocations for a fund from a DataFrame.
#
#     Args:
#         df (pd.DataFrame): DataFrame containing allocation data.
#         fund_id (str): Fund id the target allocations for.
#         date_col (str): String date column to lookup.
#
#     Returns:
#         dict[str, tuple[float, float, float]]: Mapping of allocation group to
#             a three-element tuple (lower, target, upper) of weights.
#     """
#     weight_triplet: dict[str, tuple[float, float, float]] = {}
#
#     df_flt: pd.DataFrame = df.copy()
#     if fund_id is not None: df_flt = df_flt.loc[(df["fund_id"] == fund_id)]
#
#     for _, row in df_flt.iterrows():
#         key = row["allocation_group"]
#         target = row[date_col] / 100
#         lower = target - abs(row["allow_downward_drift_pc"]) / 100
#         upper = target + row["allow_upward_drift_pc"] / 100
#         weight_triplet[key] = lower, target, upper
#
#     return weight_triplet
#
#
# def _make_assets_dict(assets: list[BaseAsset] | None, keys: list[str], group_by: str = "allocation_group"
#                       ) -> dict[str, list[BaseAsset]]:
#     res: dict[str, list[BaseAsset]] = {key: [] for key in keys}
#     for obj in (assets or []):
#         key: str | None = getattr(obj, group_by, None)
#         if key is not None and key in res:
#             res[key].append(obj)
#     return res
