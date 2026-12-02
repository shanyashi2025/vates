import pandas as pd
from collections.abc import Iterable
from typing import Any, Callable, Self, Literal, Concatenate, ParamSpec

from vates._core import ProjModelEngine, TDimVariable, make_proj_variable
from vates.utils import transition, maybe_raise_on_compare
from vates.alm.econs import Currency
from vates.alm.liabs.liability_base import BaseLiability, LiabilityPhase

_MISSING: object = object()
_P = ParamSpec("_P")
_HookPoint = Literal["on_time_change", "roll_forward", "finalize_period"]


class ExternalLiability(BaseLiability):
    """
    Externally calculated liability.
    """

    __slots__ = ('_cash_flow', '_hooks', 'tdv_cash_flow', 'tdv_output_attrs',)

    def __init__(
        self,
        *,
        model_engine: ProjModelEngine | None = None,
        liability_id: str = "",
        currency: Currency | None = None,
        entry_date: pd.Period | None = None,
        attr_aliases: dict[str, str] | None = None,
        output_attrs: list[str] | tuple[str, ...] = (),
        **kwargs
    ):
        """
        Initialize a ExternalLiability object.

        Args:
            liability_id (str): Liability identifier.
            fund_id (str): Fund identifier.
            currency (Currency): Currency of the liability.
            entry_date (pd.Period): Entry date of the liability; defaults to the period at initialization.
            attr_aliases (dict[str, str]): Dict of alias to named attribute.
            output_attrs (list[str] | tuple[str, ...]): List or tuple of attributes to output.
        """
        super().__init__(model_engine=model_engine, liability_id=liability_id, currency=currency,
                         entry_date=entry_date, attr_aliases=attr_aliases, **kwargs)
        self._cash_flow: float = 0.0
        self._hooks: dict[_HookPoint, Callable[..., None]] = {}

        create_tdv = lambda name: make_proj_variable(name, model_engine=model_engine, owner=liability_id, group='liability')
        self.tdv_cash_flow: TDimVariable = create_tdv("cash_flow")
        self.tdv_output_attrs: dict[str, TDimVariable] = {name: create_tdv(name) for name in output_attrs}

    def register_hook(self, hook_point: _HookPoint, hook_func: Callable[Concatenate[Self, _P], None]) -> None:
        """Register a function to run at a liability lifecycle hook point.

        Args:
            hook_point: Lifecycle hook point to register: ``on_time_change``,
                ``roll_forward``, or ``finalize_period``.
            hook_func: Callable receiving the liability as its first argument.
        """
        self._hooks[hook_point] = hook_func

    def record_output_attrs(self, attrs: str | Iterable[str], /) -> None:
        """Record selected liability attributes for the current period.

        The attributes must be included in ``output_attrs`` when the liability
        is initialized. Missing attributes and attributes not registered for
        output are ignored.

        Args:
            attrs: One attribute name or an iterable of attribute names to
                record for the current projection time.
        """
        t = self.time
        if isinstance(attrs, str):
            attrs = (attrs,)
        for key in attrs:
            if (tdv := self.tdv_output_attrs.get(key)) is not None and (val := getattr(self, key, _MISSING)) is not _MISSING:
                tdv[t] = val

    def _on_time_change(self) -> None:
        self._cash_flow = 0.0
        if (hook := self._hooks.get("on_time_change")) is not None:
            hook(self)

    @transition(require_not=LiabilityPhase.ROLLED, mark=LiabilityPhase.ROLLED)
    def roll_forward(self, *args: Any, **kwargs: Any) -> None:
        """Advance the liability by one period.

        If a ``roll_forward`` hook is registered, it is called with this
        liability and any arguments passed to this method. The period cash flow
        is then recorded at the current projection time.

        Args:
            *args: Positional arguments forwarded to the registered hook.
            **kwargs: Keyword arguments forwarded to the registered hook.
        """
        if (hook := self._hooks.get("roll_forward")) is not None:
            hook(self, *args, **kwargs)
        self.tdv_cash_flow[self.time] = self._cash_flow

    def finalize_period(self, *args: Any, **kwargs: Any) -> None:
        """Perform final period calculations for the liability.

        If a ``finalize_period`` hook is registered, it is called with this
        liability and any arguments passed to this method.

        Args:
            *args: Positional arguments forwarded to the registered hook.
            **kwargs: Keyword arguments forwarded to the registered hook.
        """
        if (hook := self._hooks.get("finalize_period")) is not None:
            hook(self, *args, **kwargs)

    @property
    @transition(require_all=LiabilityPhase.ROLLED)
    def cash_flow(self) -> float:
        return self._cash_flow

    @cash_flow.setter
    def cash_flow(self, value: float) -> None:
        self._cash_flow = value

    def retrieve_cash_flow(self, t: int) -> float:
        maybe_raise_on_compare(t, must_ge=0, must_le=self.time)
        return self.tdv_cash_flow[t]
