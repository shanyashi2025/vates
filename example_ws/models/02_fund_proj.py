from pathlib import Path
from vates import ProjModelEngine
from company_package import run_with_json_config, load_file_df, EconMaster, FundMaster, output_aging_assets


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
        allocation_groups_df=file_df_dict['asset_allocation_groups'],
    )

    assets_df_dict = file_df_dict
    asset_mix_df = file_df_dict["asset_mix"]
    liabs_df = file_df_dict["liabs"]
    aging_assets_output_config_df = file_df_dict.get("aging_assets_output_config")

    @model.bind_projection
    def project_funds(m: ProjModelEngine):
        t, p = m.time, m.period
        econ_master.update()

        if t == 0:
            epl_df = m.read_csv(filename_dict["epl"])
            for fund in fund_master.funds:
                fund.add_asset_from_df(df_dict=assets_df_dict, econ_master=econ_master)
                fund.add_liability_from_df(df=liabs_df, epl_df=epl_df, currencies=[])
                fund.record_on_start()

        else:
            for fund in fund_master.funds:
                fund.asset_roll_forward(econ_master=econ_master)
                fund.liability_roll_forward()
                fund.rebalance(profile_assets_df_dict=assets_df_dict, econ_master=econ_master, asset_mix_df=asset_mix_df)
                fund.asset_control()
                if not fund.is_shareholder_fund:
                    fund.transfer_out_unallocated_cash(to_fund=fund_master.sh_fund)
                fund.record_unallocated_cash("eop")

        # --- output aging assets ---
        if aging_assets_output_config_df is not None and (
                p.year * 100 + p.month) in aging_assets_output_config_df.index:
            all_assets = []
            for fund in fund_master.funds:
                all_assets.extend(fund.constituents.assets)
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
