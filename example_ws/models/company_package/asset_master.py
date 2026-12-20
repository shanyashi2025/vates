import math
import numpy as np
import pandas as pd
from enum import Enum, unique
from typing import NamedTuple, Self

from vates import ProjModelEngine
from vates.alm import create_asset, BaseAsset, Cash, Bond, Equity, EquityOption
from .asset_serialization import CashRecord, BondRecord, EquityRecord
from .econ_master import EconMaster

ASSET_CATEGORY_MAPPING = {
    'cash': 'CASH',
    'equity': 'EQUITY',
    'bond': 'BOND',
    'equity_option': 'EQ_DERIV'
}

@unique
class IFRSClassification(Enum):
    FVTPL = "FVTPL"
    FVOCI = "FVOCI"
    AC = "AC"

class IFRSBasis(NamedTuple):
    IFRS_BS: str
    IFRS_PL: str

@unique
class LocalClassification(Enum):
    FVTPL = "FVTPL"
    FVOCI = "FVOCI"
    AC = "AC"

class LocalBasis(NamedTuple):
    LOCAL_BS: str
    LOCAL_PL: str

@unique
class StatClassification(Enum):
    FVTPL = "FVTPL"
    FVOCI = "FVOCI"
    AC = "AC"

class StatBasis(NamedTuple):
    BSV: str
    FAV: str

class AssetReportMapping:

    _ifrs_report_mapping: dict[tuple, IFRSBasis] = {
        ('cash', IFRSClassification.FVTPL): IFRSBasis(IFRS_BS="market_value", IFRS_PL="market_value"),
        ('equity', IFRSClassification.FVTPL): IFRSBasis(IFRS_BS="market_value", IFRS_PL="market_value"),
        ('equity', IFRSClassification.FVOCI): IFRSBasis(IFRS_BS="market_value", IFRS_PL="historical_cost"),
        ('bond', IFRSClassification.FVTPL): IFRSBasis(IFRS_BS="market_value", IFRS_PL="market_value"),
        ('bond', IFRSClassification.FVOCI): IFRSBasis(IFRS_BS="market_value", IFRS_PL="amortized_cost"),
        ('bond', IFRSClassification.AC): IFRSBasis(IFRS_BS="amortized_cost", IFRS_PL="amortized_cost"),
        ('equity_option', IFRSClassification.FVTPL): IFRSBasis(IFRS_BS="market_value", IFRS_PL="market_value"),
    }

    _local_report_mapping: dict[tuple, LocalBasis] = {
        ('cash', LocalClassification.FVTPL): LocalBasis(LOCAL_BS="market_value", LOCAL_PL="market_value"),
        ('equity', LocalClassification.FVTPL): LocalBasis(LOCAL_BS="market_value", LOCAL_PL="market_value"),
        ('equity', LocalClassification.FVOCI): LocalBasis(LOCAL_BS="market_value", LOCAL_PL="historical_cost"),
        ('bond', LocalClassification.FVTPL): LocalBasis(LOCAL_BS="market_value", LOCAL_PL="market_value"),
        ('bond', LocalClassification.FVOCI): LocalBasis(LOCAL_BS="market_value", LOCAL_PL="amortized_cost"),
        ('bond', LocalClassification.AC): LocalBasis(LOCAL_BS="amortized_cost", LOCAL_PL="amortized_cost"),
        ('equity_option', LocalClassification.FVTPL): LocalBasis(LOCAL_BS="market_value", LOCAL_PL="market_value"),
    }

    _stat_report_mapping: dict[tuple, StatBasis] = {
        ('cash', StatClassification.FVTPL): StatBasis(BSV="market_value", FAV="market_value"),
        ('equity', StatClassification.FVTPL): StatBasis(BSV="market_value", FAV="market_value"),
        ('equity', StatClassification.FVOCI): StatBasis(BSV="market_value", FAV="historical_cost"),
        ('bond', StatClassification.FVTPL): StatBasis(BSV="market_value", FAV="market_value"),
        ('bond', StatClassification.FVOCI): StatBasis(BSV="market_value", FAV="amortized_cost"),
        ('bond', StatClassification.AC): StatBasis(BSV="amortized_cost", FAV="amortized_cost"),
        ('equity_option', StatClassification.FVTPL): StatBasis(BSV="market_value", FAV="market_value"),
    }

    _identities: dict[tuple, dict[str, str]] = {}

    @classmethod
    def to_dict(cls, asset_class: str, ifrs_classification: str, local_classification: str,
                stat_classification: str) -> dict[str, str]:
        key = (asset_class, ifrs_classification, local_classification, stat_classification)
        if key in cls._identities:
            return cls._identities[key]

        _ifrs_classification = IFRSClassification[ifrs_classification.upper()]
        _local_classification = LocalClassification[local_classification.upper()]
        _stat_classification = StatClassification[stat_classification.upper()]

        _ifrs_rep_item = cls._ifrs_report_mapping[(asset_class, _ifrs_classification)]
        _local_rep_item = cls._local_report_mapping[(asset_class, _local_classification)]
        _stat_rep_item = cls._stat_report_mapping[(asset_class, _stat_classification)]

        mapping: dict[str, str] = {
            "MV": "market_value",
            **_ifrs_rep_item._asdict(),
            **_local_rep_item._asdict(),
            **_stat_rep_item._asdict(),
        }

        cls._identities[key] = mapping
        return mapping


class AssetMaster:

    pipe_operator: str = "|>"

    def __init__(
        self,
        *,
        cash_ls: list[Cash] | None = None,
        bond_ls: list[Bond] | None = None,
        equity_ls: list[Equity] | None = None,
        equity_option_ls: list[EquityOption] | None = None
    ):
        self.cash_ls: list[Cash] = cash_ls or []
        self.bond_ls: list[Bond] = bond_ls or []
        self.equity_ls: list[Equity] = equity_ls or []
        self.equity_option_ls: list[EquityOption] = equity_option_ls or []

    @property
    def all(self) -> list[BaseAsset]:
        return self.cash_ls + self.bond_ls + self.equity_ls + self.equity_option_ls

    @classmethod
    def existing_from_df(
        cls,
        df_dict: dict[str, pd.DataFrame],
        *,
        model_engine: ProjModelEngine,
        econ_master: EconMaster,
        fund_id: str | None = None
    ) -> Self:
        """
        Build existing assets objects from a dictionary of DataFrame and add them to a fund if provided.

        Args:
            model_engine: Model engine object.
            df_dict (dict[str, pd.DataFrame]): Dictionary of DataFrame containing asset data.
            econ_master (EconMaster): EconMaster object
            fund_id (str | None): Fund id to filter the df, or None.

        Returns:
            An AssetMaster object.
        """
        cash_ls = cls.build_assets_cash_from_df(
            model_engine=model_engine, df=df_dict['assets_cash'].copy(), fund_id=fund_id, econ_master=econ_master)
        if df_dict.get(name := 'assets_equity', None) is not None:
            equity_ls = cls.build_assets_equity_from_df(
                model_engine=model_engine, df=df_dict[name].copy(), fund_id=fund_id, econ_master=econ_master)
        else:
            equity_ls = []
        if df_dict.get(name := 'assets_bond', None) is not None:
            bond_ls = cls.build_assets_bond_from_df(
                model_engine=model_engine, df=df_dict[name].copy(), fund_id=fund_id, econ_master=econ_master,
                bond_cash_flow_df= df_dict.get('bond_cash_flow', None))
        else:
            bond_ls = []
        if df_dict.get(name := 'assets_equity_option', None) is not None:
            equity_option_ls = cls.build_assets_equity_option_from_df(
                model_engine=model_engine, df=df_dict[name].copy(), fund_id=fund_id, econ_master=econ_master)
        else:
            equity_option_ls = []

        return cls(cash_ls=cash_ls, bond_ls=bond_ls, equity_ls=equity_ls, equity_option_ls=equity_option_ls)

    @classmethod
    def profile_from_df(
        cls,
        df_dict: dict[str, pd.DataFrame],
        *,
        model_engine: ProjModelEngine,
        econ_master: EconMaster,
        fund_id: str | None = None,
    ) -> Self:
        """
        Build profile assets objects from a dictionary of DataFrame.

        Args:
            model_engine: Model engine object.
            df_dict (dict[str, pd.DataFrame]): Dictionary of DataFrame containing asset data.
            econ_master (EconMaster): EconMaster object
            fund_id (str): Fund id to filter the df.

        Returns:
            dict[str, list[BaseAsset]]: Dictionary of list of asset objects.
        """

        equity_ls = []
        bond_ls = []

        if df_dict.get(name := 'profile_equity', None) is not None:
            equity_ls = cls.build_profile_equity_from_df(
                model_engine=model_engine, df=df_dict[name].copy(), fund_id=fund_id, econ_master=econ_master)
        if df_dict.get(name := 'profile_bond', None) is not None:
            bond_ls = cls.build_profile_bond_from_df(
                model_engine=model_engine, df=df_dict[name].copy(), fund_id=fund_id, econ_master=econ_master)

        return cls(bond_ls=bond_ls, equity_ls=equity_ls)

    @classmethod
    def build_assets_cash_from_df(
        cls,
        df: pd.DataFrame,
        *,
        model_engine: ProjModelEngine,
        fund_id: str | None,
        econ_master: EconMaster,
    ) -> list:
        """
        Build cash asset objects from a DataFrame and add them to a fund if provided.

        Args:
            model_engine: Model engine object.
            df (pd.DataFrame): DataFrame containing cash asset data.
            fund_id (str | None): Fund id to filter the df, or None.
            econ_master (EconMaster): EconMaster object

        Returns:
            list: List of Cash asset objects.
        """
        ls = []

        df: pd.DataFrame = df.copy()
        if fund_id is not None:
            df = df.loc[(df["fund_id"] == fund_id)]
        df["asset_id"] = df.index
        if "valuation_date" not in df.columns:
            p = model_engine.period or model_engine.START_DATE
            df["valuation_date"] = pd.PeriodIndex([p] * len(df), freq="M")

        records = CashRecord.from_df(df)

        for rec in records:
            # create instance
            obj = create_asset(
                "cash",
                model_engine=model_engine,
                currency=econ_master.get_currency(rec.currency_id),
                category=ASSET_CATEGORY_MAPPING["cash"],
                measure_to_attr=AssetReportMapping.to_dict(asset_class="cash",
                                                        ifrs_classification=rec.ifrs_classification,
                                                        local_classification=rec.local_classification,
                                                        stat_classification=rec.stat_classification),
                **rec.to_dict(),
            )
            # append to list
            ls.append(obj)

        return ls

    @classmethod
    def build_assets_bond_from_df(
        cls,
        df: pd.DataFrame,
        *,
        model_engine: ProjModelEngine,
        fund_id: str | None,
        bond_cash_flow_df: pd.DataFrame | None = None,
        econ_master: EconMaster,
    ) -> list:
        """
        Build bond asset objects from a DataFrame and add them to a fund if provided.

        Args:
            model_engine: Model object.
            df (pd.DataFrame): DataFrame containing bond asset data.
            fund_id (str | None): Fund id to filter the df, or None.
            bond_cash_flow_df (pd.DataFrame): DataFrame of bond cash flow.
            econ_master (EconMaster): EconMaster object

        Returns:
            list: List of Bond asset objects.
        """
        ls = []

        df: pd.DataFrame = df.copy()
        if fund_id is not None:
            df = df.loc[(df["fund_id"] == fund_id)]
        df["asset_id"] = df.index
        if "valuation_date" not in df.columns:
            p = model_engine.period or model_engine.START_DATE
            df["valuation_date"] = pd.PeriodIndex([p] * len(df), freq="M")

        records = BondRecord.from_df(df)

        for rec in records:
            bond_cash_flow = cls.match_bond_cash_flow(
                bond_cash_flow_id=rec.bond_cash_flow_id,
                df=bond_cash_flow_df,
                n_months = (pd.Period(rec.maturity_date, freq="M") - pd.Period(rec.issue_date, freq="M")).n,
            )

            if pd.isna(rec.build_pipeline):
                build_pipeline = None
            else:
                build_pipeline: list[str | tuple[str, dict]] = rec.build_pipeline.split(cls.pipe_operator)
                for i, item in enumerate(build_pipeline):
                    if item == "prob_of_default":
                        build_pipeline[i] = ("prob_of_default", {"credit_spread": rec.credit_spread})
                    elif item == "risk_neutralize":
                        build_pipeline[i] = ("risk_neutralize", {"adjust_via": "face_value"})
            kwargs = rec.to_dict()
            kwargs.pop("build_pipeline")

            # create instance
            obj = create_asset(
                "bond",
                model_engine=model_engine,
                build_pipeline=build_pipeline,
                bond_cash_flow=bond_cash_flow,
                amortized_price=rec.amortized_price_dirty,
                market_price=rec.market_price_dirty,
                currency=econ_master.get_currency(rec.currency_id),
                yield_curve=econ_master.get_risk_adj_curve((rec.base_yield_curve_id, rec.spread_id)),
                default_risk=econ_master.get_default_risk(rec.default_risk_id),
                category=ASSET_CATEGORY_MAPPING["bond"],
                measure_to_attr=AssetReportMapping.to_dict(asset_class="bond",
                                                        ifrs_classification=rec.ifrs_classification,
                                                        local_classification=rec.local_classification,
                                                        stat_classification=rec.stat_classification),
                **kwargs,
            )
            # append to list
            ls.append(obj)

        return ls

    @classmethod
    def match_bond_cash_flow(
        cls,
        bond_cash_flow_id: str,
        df: pd.DataFrame | None,
        *,
        n_months: int = 0,
    ) -> dict[str, np.ndarray] | None:
        if bond_cash_flow_id.lower() == "none":
            return None

        if df is None:
            raise ValueError(f"Require bond_cash_flow_id: '{bond_cash_flow_id}', but data is not provided.")

        principal = np.zeros(n_months)
        coupon = np.zeros(n_months)
        accrued_interest = np.zeros(n_months)

        df = df.loc[(df["bond_cash_flow_id"] == bond_cash_flow_id)].astype(
            {"month": int, "principal": float, "coupon": float}).set_index("month")

        for i in range(n_months):
            month = i + 1
            if month in df.index:
                principal[i] = df.at[month, "principal"]
                coupon[i] = df.at[month, "coupon"]
                accrued_interest[i] = df.at[month, "accrued_interest"]

        return {"principal": principal, "coupon": coupon, "accrued_interest": accrued_interest}

    @classmethod
    def build_profile_bond_from_df(
        cls,
        df: pd.DataFrame,
        *,
        model_engine: ProjModelEngine,
        fund_id: str | None,
        econ_master: EconMaster,
    ) -> list:
        """
        Build a profile of bond assets for a fund from a DataFrame.

        Args:
            model_engine: Model object.
            df (pd.DataFrame): DataFrame containing bond profile data.
            fund_id (str): Fund id to filter the df.
            econ_master (EconMaster): EconMaster object.

        Returns:
            list: List of Bond asset objects for the profile.
        """
        ls = []

        df: pd.DataFrame = df.copy()
        if fund_id is not None:
            df = df.loc[(df["fund_id"] == fund_id)]
        p: pd.Period = model_engine.period
        str_cal_ym = str(p.year * 100 + p.month)

        df["asset_id"] = str_cal_ym + df.index
        df["valuation_date"] = pd.PeriodIndex([p] * len(df), freq="M")
        df["issue_date"] = pd.PeriodIndex([p] * len(df), freq="M")
        df["maturity_date"] = df["issue_date"] + df["maturity_term_y"] * 12
        df["market_price_dirty"] = df["face_value"]  # purchase at par
        df["amortized_price_dirty"] = df["face_value"]

        records = BondRecord.from_df(df)

        for rec in records:
            kwargs = rec.to_dict()
            kwargs.pop("build_pipeline")

            obj = create_asset(
                "bond",
                model_engine=model_engine,
                build_pipeline=["coupon_rate"],
                amortized_price=rec.amortized_price_dirty,
                market_price=rec.market_price_dirty,
                currency=econ_master.get_currency(rec.currency_id),
                yield_curve=econ_master.get_risk_adj_curve((rec.base_yield_curve_id, rec.spread_id)),
                default_risk=econ_master.get_default_risk(rec.default_risk_id),
                category=ASSET_CATEGORY_MAPPING["bond"],
                measure_to_attr=AssetReportMapping.to_dict(asset_class="bond",
                                                        ifrs_classification=rec.ifrs_classification,
                                                        local_classification=rec.local_classification,
                                                        stat_classification=rec.stat_classification),
                **kwargs,
            )
            # append to list
            ls.append(obj)

        return ls

    @classmethod
    def build_assets_equity_from_df(
        cls,
        df: pd.DataFrame,
        *,
        model_engine: ProjModelEngine,
        fund_id: str | None,
        econ_master: EconMaster,
    ) -> list:
        """
        Build equity asset objects from a DataFrame and add them to a fund if provided.

        Args:
            model_engine: Model object.
            df (pd.DataFrame): DataFrame containing equity asset data.
            fund_id (str | None): Fund id to filter the df, or None.
            econ_master (EconMaster): EconMaster object.

        Returns:
            list: List of Equity asset objects.
        """
        ls = []

        df: pd.DataFrame = df.copy()
        if fund_id is not None:
            df = df.loc[(df["fund_id"] == fund_id)]
        df["asset_id"] = df.index
        if "valuation_date" not in df.columns:
            p = model_engine.period or model_engine.START_DATE
            df["valuation_date"] = pd.PeriodIndex([p] * len(df), freq="M")

        records = EquityRecord.from_df(df)

        for rec in records:
            # create instance
            obj = create_asset(
                "equity",
                model_engine=model_engine,
                currency=econ_master.get_currency(rec.currency_id),
                equity_index=econ_master.get_equity_index(rec.equity_index_id),
                category=ASSET_CATEGORY_MAPPING["equity"],
                measure_to_attr=AssetReportMapping.to_dict(asset_class="equity",
                                                        ifrs_classification=rec.ifrs_classification,
                                                        local_classification=rec.local_classification,
                                                        stat_classification=rec.stat_classification),
                **rec.to_dict(),
            )
            # append to list
            ls.append(obj)

        return ls

    @classmethod
    def build_profile_equity_from_df(
        cls,
        df: pd.DataFrame,
        *,
        model_engine: ProjModelEngine,
        fund_id: str | None,
        econ_master: EconMaster,
    ) -> list:
        """
        Build a profile of equity assets for a fund from a DataFrame.

        Args:
            model_engine: Model object.
            df (pd.DataFrame): DataFrame containing equity asset data.
            fund_id (str): Fund id to filter the df.
            econ_master (EconMaster): EconMaster object.

        Returns:
            list: List of Equity asset objects for the profile.
        """
        ls = []

        df: pd.DataFrame = df.copy()
        if fund_id is not None:
            df = df.loc[(df["fund_id"] == fund_id)]
        p: pd.Period = model_engine.period
        str_cal_ym = str(p.year * 100 + p.month)
        df["asset_id"] = str_cal_ym + df.index
        df["valuation_date"] = pd.PeriodIndex([p] * len(df), freq="M")
        df["market_value"] = df["amount"]

        records = EquityRecord.from_df(df)

        for rec in records:
            # create instance
            obj = create_asset(
                "equity",
                model_engine=model_engine,
                currency=econ_master.get_currency(rec.currency_id),
                equity_index=econ_master.get_equity_index(rec.equity_index_id),
                category=ASSET_CATEGORY_MAPPING["equity"],
                measure_to_attr=AssetReportMapping.to_dict(asset_class="equity",
                                                        ifrs_classification=rec.ifrs_classification,
                                                        local_classification=rec.local_classification,
                                                        stat_classification=rec.stat_classification),
                **rec.to_dict(),
            )
            # append to list
            ls.append(obj)

        return ls

    @classmethod
    def build_assets_equity_option_from_df(
        cls,
        df: pd.DataFrame,
        *,
        model_engine: ProjModelEngine,
        fund_id: str | None,
        econ_master: EconMaster,
    ) -> list:
        """
        Build equity option asset objects from a DataFrame and add them to a fund if provided.

        Args:
            model_engine: Model engine object.
            df (pd.DataFrame): DataFrame containing equity asset data.
            fund_id (str | None): Fund id to filter the df, or None.
            econ_master (EconMaster): EconMaster object.

        Returns:
            list: List of EquityOption asset objects.
        """
        ls = []

        df: pd.DataFrame = df.copy()
        if fund_id is not None:
            df = df.loc[(df["fund_id"] == fund_id)]

        for asset_id, row in df.iterrows():
            ifrs_classification = row["ifrs_classification"]
            local_classification = row["local_classification"]
            stat_classification = row["stat_classification"]
            if not "build_pipeline" in df.columns or pd.isna(row["build_pipeline"]):
                build_pipeline = None
            else:
                build_pipeline: list[str] | None = str(row["build_pipeline"]).split(cls.pipe_operator)

            # create instance
            obj = create_asset(
                "equity_option",
                model_engine=model_engine,
                build_pipeline=build_pipeline,
                asset_id=asset_id,
                measure_to_attr=AssetReportMapping.to_dict(asset_class="equity_option",
                                                        ifrs_classification=ifrs_classification,
                                                        local_classification=local_classification,
                                                        stat_classification=stat_classification),
                currency=econ_master.get_currency(row["currency_id"]),
                call_put=row["call_put"],
                exercise_date=pd.Period(row["exercise_date"], freq='M'),
                qty=row["qty"],
                price=row["price"],
                stock_price=row["stock_price"],
                strike_price=row["strike_price"],
                equity_index=econ_master.get_equity_index(row["equity_index_id"]),
                index_return_kind=row["index_return_kind"],
                risk_free_yield_curve=econ_master.get_base_yield_curve(row["risk_free_yield_curve_id"]),
                volatility=row["volatility"],
                q=row["q"],
                ifrs_classification=ifrs_classification,
                local_classification=local_classification,
                stat_classification=stat_classification,
                category=ASSET_CATEGORY_MAPPING["equity_option"],
                allocation_group=row["allocation_group"],
                fund_id=row["fund_id"],
            )
            # append to list
            ls.append(obj)

        return ls

    @classmethod
    def validate(cls, o: BaseAsset, /, rel_tol: float = 1e-6, abs_tol: float = 1e-8) -> None:
        if o.time == 0:
            return
        if isinstance(o, Cash):
            if not math.isclose(o.market_value_prev + o.interest - o.cash_flow, o.market_value_bd,
                                rel_tol=rel_tol, abs_tol=abs_tol):
                raise ValueError(
                    f"time {o.time} - {o.asset_id} - FAILED: "
                    f"'market_value_prev + interest - cash_flow == market_value_bd'; "
                    f"interest={o.interest:.4f}, cash_flow={o.cash_flow:.4f}, "
                    f"market_value_bd={o.market_value_bd:.4f}")
        elif isinstance(o, Bond):
            if not math.isclose(o.cash_flow, o.coupon + o.principal + o.recovery, rel_tol=rel_tol, abs_tol=abs_tol):
                raise ValueError(
                    f"time {o.time} - {o.asset_id} - FAILED: 'cash_flow == coupon + sale_proceeds + recovery'; "
                    f"cash_flow={o.cash_flow:.4f}, coupon={o.coupon:.4f}, principal={o.principal:.4f}, "
                    f"recovery={o.recovery:.4f}")
            if not math.isclose(o.market_value_bd - o.market_value, o.market_price * (o.qty_bd - o.qty),
                                rel_tol=rel_tol, abs_tol=abs_tol):
                raise ValueError(
                    f"time {o.time} - {o.asset_id} - FAILED: "
                    f"'market_value_bd - market_value == market_price * (qty_bd - qty)'; "
                    f"market_value_bd={o.market_value_bd:.4f}, market_value={o.market_value:.4f}, "
                    f"market_price={o.market_price:.4f}, qty_bd={o.qty_bd:.4f}, qty={o.qty:.4f}")
            if not math.isclose(o.amortized_cost_bd - o.amortized_cost_prev, o.interest - o.cash_flow - o.credit_loss,
                                rel_tol=rel_tol, abs_tol=abs_tol):
                raise ValueError(
                    f"time {o.time} - {o.asset_id} - FAILED: "
                    f"'amortized_cost_bd - amortized_cost_prev == interest - cash_flow - credit_loss'; "
                    f"amortized_cost_bd={o.amortized_cost_bd:.4f}, amortized_cost_prev={o.amortized_cost_prev:.4f}, "
                    f"interest={o.interest:.4f}, cash_flow={o.cash_flow:.4f}, credit_loss={o.credit_loss:.4f}")
        elif isinstance(o, Equity):
            if not math.isclose(o.cash_flow, o.dividend, rel_tol=rel_tol, abs_tol=abs_tol):
                raise ValueError(
                    f"time {o.time} - {o.asset_id} - FAILED: 'cash_flow == dividend'; "
                    f"cash_flow={o.cash_flow:.4f}, dividend={o.dividend:.4f}")
            if not math.isclose(o.historical_cost_bd, o.historical_cost_prev, rel_tol=rel_tol, abs_tol=abs_tol):
                raise ValueError(
                    f"time {o.time} - {o.asset_id} - FAILED: 'historical_cost_bd == historical_cost_prev'; "
                    f"historical_cost_bd={o.historical_cost_bd:.4f}, historical_cost_prev={o.historical_cost_prev:.4f}")
        elif isinstance(o, EquityOption):
            pass
