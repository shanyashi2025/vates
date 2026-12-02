import pandas as pd
from typing import List

from vates import ProjModelEngine
from vates.alm import Currency, BaseLiability, ExternalLiability
from vates.utils import KeyedArray

def build_liabilities(
    *,
    model_engine: ProjModelEngine,
    df: pd.DataFrame,
    epl_df: pd.DataFrame,
    fund_id: str | None,
    currencies: List['Currency']
) -> List['BaseLiability']:
    """
    Build liability objects from a DataFrame and add them to a fund if provided.

    Args:
        model_engine: Model engine object.
        df (pd.DataFrame): DataFrame containing liability data.
        epl_df (pd.DataFrame): DataFrame containing liability epl data.
        fund_id (str | None): Fund id to filter, or None.
        currencies (list): List of Currency objects.

    Returns:
        list: List of Liab objects.
    """
    liabs = []

    df_flt: pd.DataFrame = df.copy()
    if fund_id is not None: df_flt = df_flt.loc[(df["fund_id"] == fund_id)]

    for idx, row in df_flt.iterrows():
        liab_id = row["liab_id"]
        liab_type = row["liab_type"]
        currency_id = row["currency_id"]
        currency = next((x for x in currencies if x.currency_id == currency_id), None)
        _epl_df: pd.DataFrame = epl_df[epl_df["liab_id"] == liab_id].drop("liab_id", axis=1).set_index("var_name")
        epl = KeyedArray.from_df(df=_epl_df, col_index_name='date_col')
        output_attrs_bd = row["output_vars_bd"].split(';')
        output_attrs_ad = row["output_vars_ad"].split(';')
        output_attrs_bd = [] if output_attrs_bd == 'none' else output_attrs_bd
        output_attrs_ad = [] if output_attrs_ad == 'none' else output_attrs_ad

        liab = ExternalLiability(
            model_engine=model_engine,
            liability_id=liab_id,
            liab_type=liab_type,
            epl=epl,
            fund_id=row["fund_id"],
            currency=currency,
            entry_date=pd.Period(row["entry_date"], freq='M'),
            no_pols_if=row["no_pols_if"],
            math_res_if=row["math_res_if"],
            surr_val_if=row["surr_val_if"],
            asset_share_if_bd=row["asset_share_if"],
            asset_share_if_ad=row["asset_share_if"],
            output_attrs=output_attrs_bd + output_attrs_ad,
            output_attrs_bd=output_attrs_bd,
            output_attrs_ad=output_attrs_ad,
        )
        # register hooks
        if liab_type == 'Par_CD':
            liab.register_hook("roll_forward", par_cd_roll_forward_hook)
            liab.register_hook("finalize_period", par_cd_finalize_asset_share_hook)
        elif liab_type == 'Par_CD_Flex':
            liab.register_hook("roll_forward", par_cd_flex_roll_forward_hook)
        else:
            liab.register_hook("roll_forward", liab_roll_forward_hook)

        liab.record_output_attrs(output_attrs_bd + output_attrs_ad)

        # append to list
        liabs.append(liab)

    return liabs

def par_cd_roll_forward_hook(obj,
                             inv_ret_bd: float, as_cf_ret: float | None = None, **kwargs) -> None:
    obj.asset_share_prev = obj.asset_share_if_ad
    # read epl
    epl: KeyedArray = obj.epl
    date_col: str = str(obj.period.year * 100 + obj.period.month)
    obj.no_pols_if = epl.at["no_pols_if", date_col]
    obj.math_res_if = epl.at["math_res_if", date_col]
    obj.surr_val_if = epl.at["surr_val_if", date_col]
    obj.prem_inc = epl.at["prem_inc", date_col]
    obj.comm_out = epl.at["comm_out", date_col]
    obj.exp_out = epl.at["exp_out", date_col]
    obj.death_out = epl.at["death_out", date_col]
    obj.crben_out = epl.at["crben_out", date_col]
    obj.ann_out = epl.at["ann_out", date_col]
    obj.surr_out = epl.at["surr_out", date_col]
    obj.div_out = epl.at["div_out", date_col]
    obj.invexp_out = 0  # epl.at["invexp_out", date_col]
    obj.mat_out = epl.at["mat_out", date_col]
    # calculate cash flow and asset share
    obj.inv_ret_bd = inv_ret_bd
    as_cf_ret = inv_ret_bd if as_cf_ret is None else as_cf_ret
    cash_flow = (obj.prem_inc - obj.comm_out - obj.exp_out - obj.death_out - obj.crben_out - obj.ann_out
                 - obj.surr_out - obj.mat_out - obj.div_out - obj.invexp_out)
    obj.cash_flow = cash_flow
    obj.asset_share_if_bd = obj.asset_share_prev * (1 + obj.inv_ret_bd) + cash_flow * (1 + as_cf_ret)
    obj.record_output_attrs(obj.output_attrs_bd)

def par_cd_finalize_asset_share_hook(obj, inv_ret_ad) -> None:
    ret_diff = inv_ret_ad - obj.inv_ret_bd
    obj.asset_share_if_ad = obj.asset_share_if_bd + obj.asset_share_prev * ret_diff
    obj.record_output_attrs(obj.output_attrs_ad)

def par_cd_flex_roll_forward_hook(obj,
                                  inv_ret_bd: float, as_cf_ret: float | None = None, **kwargs) -> None:
    obj.math_res_prev = obj.math_res_if
    # read epl
    epl: KeyedArray = obj.epl
    date_col: str = str(obj.period.year * 100 + obj.period.month)
    obj.no_pols_if = epl.at["no_pols_if", date_col]
    obj.math_res_if = epl.at["math_res_if", date_col]
    obj.surr_val_if = epl.at["surr_val_if", date_col]
    obj.prem_inc = epl.at["prem_inc", date_col]
    obj.comm_out = epl.at["comm_out", date_col]
    obj.exp_out = epl.at["exp_out", date_col]
    obj.death_out = epl.at["death_out", date_col]
    obj.crben_out = epl.at["crben_out", date_col]
    obj.ann_out = epl.at["ann_out", date_col]
    obj.surr_out = epl.at["surr_out", date_col]
    obj.div_out = epl.at["div_out", date_col]
    obj.invexp_out = 0  # epl.at["invexp_out", date_col]
    obj.mat_out = epl.at["mat_out", date_col]
    # calculate cash flow and asset share
    obj.inv_ret_bd = inv_ret_bd
    as_cf_ret = inv_ret_bd if as_cf_ret is None else as_cf_ret
    # as_cf_ret = getattr(obj, "as_cf_ret", None)
    # if as_cf_ret is None:
    #     as_cf_ret = obj.inv_ret_bd
    cash_flow_bf_div = (obj.prem_inc - obj.comm_out - obj.exp_out - obj.death_out - obj.ann_out - obj.surr_out
                        - obj.mat_out - obj.invexp_out)
    obj.div_out = max(cash_flow_bf_div * (1 + as_cf_ret) + obj.math_res_prev * obj.inv_ret_bd -
                      (obj.math_res_if - obj.math_res_prev), 0) * 0.7
    obj.cash_flow = cash_flow_bf_div - obj.div_out
    obj.record_output_attrs(obj.output_attrs_bd)

def liab_roll_forward_hook(obj,
                           **kwargs) -> None:
    # read epl
    epl: KeyedArray = obj.epl
    date_col: str = str(obj.period.year * 100 + obj.period.month)
    obj.no_pols_if = epl.at["no_pols_if", date_col]
    obj.math_res_if = epl.at["math_res_if", date_col]
    obj.surr_val_if = epl.at["surr_val_if", date_col]
    obj.prem_inc = epl.at["prem_inc", date_col]
    obj.comm_out = epl.at["comm_out", date_col]
    obj.exp_out = epl.at["exp_out", date_col]
    obj.death_out = epl.at["death_out", date_col]
    obj.crben_out = epl.at["crben_out", date_col]
    obj.ann_out = epl.at["ann_out", date_col]
    obj.surr_out = epl.at["surr_out", date_col]
    obj.div_out = epl.at["div_out", date_col]
    obj.invexp_out = 0  # epl.at["invexp_out", date_col]
    obj.mat_out = epl.at["mat_out", date_col]
    # calculate cash flow
    obj.cash_flow = (obj.prem_inc - obj.comm_out - obj.exp_out - obj.death_out - obj.crben_out - obj.ann_out
                     - obj.surr_out - obj.mat_out - obj.div_out - obj.invexp_out)
    obj.record_output_attrs(obj.output_attrs_bd)
