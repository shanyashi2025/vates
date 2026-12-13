from typing import Any, Literal, overload

from vates.global_conf import GLOBAL_CHECK_MODE, CheckMode
from vates.alm.assets.cash import Cash
from vates.alm.assets.bond import Bond
from vates.alm.assets.equity import Equity
from vates.alm.assets.derivatives.equity_option import EquityOption
from vates.alm.assets.builders.bond_builder import BondBuilder
from vates.alm.assets.builders.equity_option_builder import EquityOptionBuilder

_CLASS_MAPPING: dict[str | type, type] = {
    "cash": Cash,
    Cash: Cash,
    "equity": Equity,
    Equity: Equity,
    "bond": BondBuilder,
    Bond: BondBuilder,
    "equity_option": EquityOptionBuilder,
    EquityOption: EquityOptionBuilder,
}

type BuildPipeline = list[str | tuple[str, dict[str, Any]]] | None


@overload
def create_asset(cls_like: Literal["cash"] | type[Cash], /, *, build_pipeline: BuildPipeline = None,
                 check_mode: CheckMode = GLOBAL_CHECK_MODE, **kwargs) -> Cash: ...


@overload
def create_asset(cls_like: Literal["equity"] | type[Equity], /, *, build_pipeline: BuildPipeline = None,
                 check_mode: CheckMode = GLOBAL_CHECK_MODE, **kwargs) -> Equity: ...


@overload
def create_asset(cls_like: Literal["bond"] | type[Bond], /, *, build_pipeline: BuildPipeline = None,
                 check_mode: CheckMode = GLOBAL_CHECK_MODE, **kwargs) -> Bond: ...


@overload
def create_asset(cls_like: Literal["equity_option"] | type[EquityOption], /, *, build_pipeline: BuildPipeline = None,
                 check_mode: CheckMode = GLOBAL_CHECK_MODE, **kwargs) -> EquityOption: ...


@overload
def create_asset(cls_like: str | type, /, *, build_pipeline: BuildPipeline = None,
                 check_mode: CheckMode = GLOBAL_CHECK_MODE, **kwargs) -> Any: ...


def create_asset(cls_like: str | type, /, *, build_pipeline: BuildPipeline = None,
                 check_mode: CheckMode = GLOBAL_CHECK_MODE, **kwargs) -> Any:
    """
    Factory function to create an asset.

    Args:
        cls_like: Asset class, 'cash', 'equity', 'bond', 'equity_option'
        build_pipeline (list[str | tuple[str, dict] | None): Build pipeline, values can be either a key (str)
            or a tuple of (key, kwargs (dict)) pairs.
        check_mode (CheckMode): Check mode for validation against `build_pipeline`, defaults to `GLOBAL_CHECK_MODE`.
        **kwargs: Parameters.

    Returns:
        Asset: The constructed Asset object.

    Raises:
        ValueError: If `cls_like` is not a valid asset class name.
        ValueError (ERROR `check_mode`): If the class doesn't have 'build' method but `build_pipeline` is provided.
    """
    cls = _CLASS_MAPPING.get(cls_like, None) or cls_like
    if hasattr(cls, "build"):
        return cls(**kwargs).build(build_pipeline)
    if build_pipeline:
        check_mode.emit(f"{cls_like}: {build_pipeline=} are ignored as class {cls} doesn't have 'build' method.")
    return cls(**kwargs)
