import numpy as np
import pandas as pd
from pathlib import Path
from vates import StochExecutor, ProjModelEngine, make_proj_variable
from vates.alm import Cash, BondFixed
from vates.utils import KeyedArray
from company_package import (
    run_with_json_config,
    parse_int_list_from_str,
    load_file_df,
    EconMaster,
    AssetMaster,
    FundMaster,
    build_liabs,
    fund_rebalance,
)

try:
    import pyarrow.dataset as ds
except ImportError as e:
    raise ImportError(f"need to install `pyarrow` library (pip install pyarrow)") from e


def fund_projection(model: ProjModelEngine, esg_params: dict, esg_filename: str, assets_df_dict: dict,
                    liabs_df: pd.DataFrame, epl_df: pd.DataFrame, funds_df: pd.DataFrame,
                    asset_allocation_groups_df: pd.DataFrame, asset_mix_df: pd.DataFrame):

    t, p = model.time, model.period
    str_date = str(p.year * 100 + p.month)

    def _get_esg_step(period: pd.Period):
        return 1 if period.year == model.START_YEAR else 12

    if t == 0:
        # build esg master
        filepath = model.get_filepath(esg_filename)
        dataset = ds.dataset(filepath, format="parquet")
        table = dataset.scanner(filter=ds.field("SIMULATION") == model.SIMULATION).to_table()
        esg_df = table.to_pandas().drop('SIMULATION', axis=1)  # drop SIMULATION column

        model.econ_master = EconMaster.from_df(
            model_engine=model,
            esg_params=esg_params,
            esg_df=esg_df,
            esg_step_map=_get_esg_step
        )
        model.econ_master.update()

        deflators_df = esg_df[(esg_df["CLASS"]=='VALN') & (esg_df["MEASURE"]=='DEF')].set_index(['ECONOMY', 'CLASS', 'MEASURE', 'TERM'])
        model.deflators_kr = KeyedArray.from_df(deflators_df)
        model.deflators = np.zeros(model.MAX_T + 1)
        model.deflators[0] = model.deflators_kr.at[('CNY', 'VALN', 'DEF', 0), str_date]

        # build fund master
        model.fund_master = FundMaster.from_df(
            df=funds_df,
            model_engine=model,
            asset_allocation_groups_df=asset_allocation_groups_df,
        )

        model.liab_cf = {}
        for fund in model.fund_master.funds:
            fund_id = fund.fund_id
            existing_assets = AssetMaster.existing_from_df(
                assets_df_dict, model_engine=model, econ_master=model.econ_master, fund_id=fund_id
            ).all
            fund.add_asset(existing_assets)
            if fund is not model.fund_master.sh_fund:
                existing_liabs = build_liabs(model_engine=model, df=liabs_df, epl_df=epl_df, fund_id=fund_id, currencies=[])
                fund.add_liability(existing_liabs)

            fund.record_on_start()
            model.liab_cf[fund] = np.zeros(model.MAX_T + 1)

    else:  # t > 1
        model.econ_master.update()
        esg_step = _get_esg_step(p)
        if esg_step == 1:
            model.deflators[t] = model.deflators_kr.at[('CNY', 'VALN', 'DEF', 0), str_date]
        elif (p.month % esg_step) == 1:
            d0 = model.deflators[t - 1]
            d1 = model.deflators_kr.at[('CNY', 'VALN', 'DEF', 0), str(p.year * 100 + p.month + esg_step - 1)]
            k = (d1 / d0) ** (1 / esg_step)
            for i in range(esg_step):
                model.deflators[t + i] = model.deflators[t + i - 1] * k

        for fund in model.fund_master.funds:  # ensure that sh_fund sit in the last
            fund_id = fund.fund_id
            rebalance_params = model.fund_master.rebalance_params_dict[fund_id]

            # step 1: assets roll forward
            is_update_bond_mv_price = (p.year == model.START_YEAR) or (p.month % esg_step == 0)
            for asset in fund.assets:
                if isinstance(asset, Cash):
                    if asset.nominal >= 0:
                        ret_id = getattr(asset, "positive_cash_balance_ret_id")
                    else:
                        ret_id = getattr(asset, "negative_cash_balance_ret_id")
                    ret = (1 + model.econ_master.econ_asm[ret_id]) ** (1 / 12) - 1
                    asset.roll_forward(rate_of_return=ret)
                elif isinstance(asset, BondFixed) and not is_update_bond_mv_price:
                    mv_price = asset._mv_price_dirty
                    asset.roll_forward()
                    asset._mv_price_dirty = mv_price
                else:
                    asset.roll_forward()

            fund.record_before_dealing(scope="assets")

            # step 2: liabs roll forward
            inv_ret_bd = fund.report_rate_of_return_bd("FAV")
            as_cf_ret = 0  # # specify the rate
            for liab in fund.liabilities:
                liab.roll_forward(inv_ret_bd=inv_ret_bd, as_cf_ret=as_cf_ret)
            fund.record_before_dealing(scope="liabs")

            # step 3: rebalance if needed
            fund_rebalance(
                model_engine=model,
                fund=fund,
                rebalance_params=rebalance_params,
                assets_df_dict=assets_df_dict,
                econs=model.econ_master,
                asset_mix_df=asset_mix_df
            )

            # step 4: liabs update after dealing (ad)
            inv_ret_ad = fund.report_rate_of_return_ad("FAV")
            for liab in fund.liabilities:
                liab.close_dealing(inv_ret_ad=inv_ret_ad)
            fund.record_after_dealing(scope="liabs")

            # step 5: transfer free proceeds to shareholder fund
            amount = fund.unallocated_cash_balance
            fund.apply_other_cash_flow(-amount, kind="proceeds_transfer")  # just take out, shareholder fund is None
            fund.record_unallocated_cash("eop")

            # step 6: store liability cash flow
            model.liab_cf[fund][t] = fund.liability_cash_flow

    if t == model.MAX_T:
        model.bel_dict = {}
        for fund in model.fund_master.funds:
            fund_id = fund.fund_id
            model.bel_dict[fund_id] = make_proj_variable('BEL', variable_type="c", model_engine=model, owner=fund_id, group='fund')
            model.bel_dict[fund_id].result = - np.dot(model.liab_cf[fund], model.deflators)


def stoch_ec_mvl(simulations: str, start_year: int, start_month: int, end_year: int, scenario: str, max_workers: int,
                 input_directories: list[str], workspace_directory: str | None = None, results_directory: str = "",
                 slug: str = "stoch_ec_mvl", description: str = "Stochastic EC MVL model"):
    stoch = StochExecutor(
        slug=slug,
        description=f"{description}, simulations: {simulations}, scenario: '{scenario}', "
                    f"from {start_year}/{start_month} to {end_year}/12."
    )
    stoch.configure_run(
        simulations=parse_int_list_from_str(simulations),
        start_year=start_year,
        start_month=start_month,
        end_year=end_year,
        end_month=12,
        scenario=scenario,
        max_workers=max_workers,
        workspace_directory=workspace_directory or Path.cwd(),
        input_directories=input_directories,
        results_directory=results_directory
    )
    stoch.bind_projection(fund_projection)

    df = stoch.read_csv("_file_names.csv", index_col="table")
    filename_dict = {idx: row[stoch.SCENARIO] for idx, row in df.iterrows()}
    file_read_args = stoch.load_json("_file_read_config.json")
    file_df_dict = load_file_df(stoch.read_csv, filename_dict, file_read_args, exclude=["esg_params", "esg"])

    assets_df_dict = file_df_dict
    asset_mix_df = file_df_dict["asset_mix"]
    liabs_df = file_df_dict["liabs"]
    epl_df = file_df_dict["epl"]

    stoch.run(
        projection_kwargs={
            "esg_params": stoch.load_json(filename_dict["esg_params"]),
            "esg_filename": filename_dict["esg"],
            "assets_df_dict": assets_df_dict,
            "liabs_df": liabs_df,
            "epl_df": epl_df,
            "funds_df": file_df_dict['funds'],
            "asset_allocation_groups_df": file_df_dict['asset_allocation_groups'],
            "asset_mix_df": asset_mix_df,
        }
    )

    return stoch


def main():
    run_with_json_config(stoch_ec_mvl)


if __name__ == "__main__":
    main()
