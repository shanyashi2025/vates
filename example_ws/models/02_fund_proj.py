from pathlib import Path
from vates import ProjModelEngine
from vates.alm import Cash
from company_package import (
    run_with_json_config,
    load_file_df,
    EconMaster,
    AssetMaster,
    FundMaster,
    build_liabs,
    fund_rebalance,
    output_aging_assets,
)


def fund_model(start_year: int, start_month: int, end_year: int, scenario: str, input_directories: list[str],
               workspace_directory: str | None = None, results_directory: str = "",
               slug: str = "fund_model", description: str = "Fund level projection"):
    model = ProjModelEngine(
        slug=slug,
        description=f"{description}, scenario: '{scenario}', from {start_year}/{start_month} to {end_year}/12."
    )
    model.configure_run(
        start_year=start_year,
        start_month=start_month,
        end_year=end_year,
        end_month=12,
        scenario=scenario,
        workspace_directory=workspace_directory or Path.cwd(),
        input_directories=input_directories,
        results_directory=results_directory
    )

    df = model.read_csv("_file_names.csv", index_col="table")
    filename_dict = {idx: row[model.SCENARIO] for idx, row in df.iterrows()}
    file_read_args = model.load_json("_file_read_config.json")
    file_df_dict = load_file_df(model.read_csv, filename_dict, file_read_args, exclude=["esg_params", "esg", "epl"])

    # build esg master
    econ_master = EconMaster.from_df(
        model_engine=model,
        esg_params=model.load_json(filename_dict["esg_params"]),
        esg_df=model.read_csv(filename_dict["esg"]),
        econ_asm_df=file_df_dict["econ_asm"],
    )
    # build fund master
    fund_master = FundMaster.from_df(
        df=file_df_dict['funds'],
        model_engine=model,
        asset_allocation_groups_df=file_df_dict['asset_allocation_groups'],
    )

    assets_df_dict = file_df_dict
    asset_mix_df = file_df_dict["asset_mix"]
    liabs_df = file_df_dict["liabs"]
    aging_assets_output_config_df = file_df_dict.get("aging_assets_output_config")

    @model.bind_projection
    def fund_projection(m: ProjModelEngine):
        t, p = m.time, m.period
        econ_master.update()

        if t == 0:
            epl_df = m.read_csv(filename_dict["epl"])
            for fund in fund_master.funds:
                fund_id = fund.fund_id
                existing_assets = AssetMaster.existing_from_df(
                    assets_df_dict, model_engine=m, econ_master=econ_master, fund_id=fund_id
                ).all
                fund.add_asset(existing_assets)
                if fund is not fund_master.sh_fund:
                    existing_liabs = build_liabs(model_engine=m, df=liabs_df, epl_df=epl_df, fund_id=fund_id, currencies=[])
                    fund.add_liability(existing_liabs)

                fund.record_on_start()

        else:
            for fund in fund_master.ph_funds + ([fund_master.sh_fund] if fund_master.sh_fund else []):  # ensure that sh_fund sit in the last
                fund_id = fund.fund_id
                rebalance_params = fund_master.rebalance_params_dict[fund_id]
                is_sh_fund = fund is fund_master.sh_fund

                # step 1: assets roll forward
                for asset in fund.assets:
                    if isinstance(asset, Cash):
                        if asset.nominal >= 0:
                            ret_id = getattr(asset, "positive_cash_balance_ret_id")
                        else:
                            ret_id = getattr(asset, "negative_cash_balance_ret_id")
                        ret = (1 + econ_master.econ_asm[ret_id]) ** (1/12) - 1
                        asset.roll_forward(rate_of_return=ret)
                    else:
                        asset.roll_forward()
                fund.record_before_dealing(scope="assets")

                # step 2: liabs roll forward
                inv_ret_bd = fund.report_rate_of_return_bd("FAV")
                as_cf_ret = 0  # specify the rate
                for liab in fund.liabilities:
                    liab.roll_forward(inv_ret_bd=inv_ret_bd, as_cf_ret=as_cf_ret)
                fund.record_before_dealing(scope="liabs")

                # step 3: rebalance if needed
                fund_rebalance(
                    model_engine=model,
                    fund=fund,
                    rebalance_params=rebalance_params,
                    assets_df_dict=assets_df_dict,
                    econs=econ_master,
                    asset_mix_df=asset_mix_df
                )

                # step 4: liabs update after dealing (ad)
                inv_ret_ad = fund.report_rate_of_return_ad("FAV")
                for liab in fund.liabilities:
                    liab.close_dealing(inv_ret_ad=inv_ret_ad)
                fund.record_after_dealing(scope="liabs")

                # step 5: transfer free proceeds to shareholder fund
                if not is_sh_fund:
                    amount = fund.unallocated_cash_balance
                    fund.apply_other_cash_flow(-amount, kind="proceeds_transfer")
                    fund_master.sh_fund.apply_other_cash_flow(amount, kind="proceeds_transfer")
                fund.record_unallocated_cash("eop")

        # --- output aging assets ---
        if aging_assets_output_config_df is not None and (
                p.year * 100 + p.month) in aging_assets_output_config_df.index:
            all_assets = []
            for fund in fund_master.funds:
                all_assets.extend(fund.assets)
            output_aging_assets(
                assets=all_assets,
                config_df=aging_assets_output_config_df,
                date_index=p.year * 100 + p.month,
                output_rootpath=model.WORKSPACE_DIRECTORY_PATH
            )

    model.run()
    return model


def main():
    run_with_json_config(fund_model)


if __name__ == "__main__":
    main()
