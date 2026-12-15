"""Time-step markers and guards for period-dependent state."""

from __future__ import annotations

import functools
import warnings

from vates.global_conf import GLOBAL_CHECK_MODE, CheckMode

__all__ = ["TimeMarker", "time_guard"]


class TimeMarker:
    """Track the most recent time step at which an object was marked."""

    __slots__ = ("_time",)

    def __init__(self, *, initial_time: int | None = None) -> None:
        if initial_time is not None:
            self._validate_time(initial_time)
        self._time = initial_time

    @property
    def last(self) -> int | None:
        """Return the most recently marked time step, if any."""
        return self._time

    def mark(self, t: int) -> None:
        """Set the marker to time step ``t``."""
        self._validate_time(t)
        self._time = t

    def require_at(self, t: int, *, check_mode: CheckMode | None = None) -> None:
        """Require that the marker is set at time step ``t``."""
        self._validate_time(t)
        mode = self._resolve_mode(check_mode)
        if mode is CheckMode.IGNORE or self._time == t:
            return
        self._emit(f"Expected marker at t={t}; last marked at t={self._time}.", mode)

    def require_not_at(self, t: int, *, check_mode: CheckMode | None = None) -> None:
        """Require that the marker is not already set at time step ``t``."""
        self._validate_time(t)
        mode = self._resolve_mode(check_mode)
        if mode is CheckMode.IGNORE or self._time != t:
            return
        self._emit(f"Marker already set at t={t}.", mode)

    @staticmethod
    def _resolve_mode(check_mode: CheckMode | None) -> CheckMode:
        mode = GLOBAL_CHECK_MODE if check_mode is None else check_mode
        if not isinstance(mode, CheckMode):
            raise TypeError(f"Invalid type of 'check_mode': {type(mode).__name__}, "
                            f"expected 'CheckMode'.")
        return mode

    @staticmethod
    def _validate_time(t: object) -> None:
        if not isinstance(t, int) or isinstance(t, bool):
            raise TypeError(f"Invalid type of 't': {type(t).__name__}, expected 'int'.")

    @staticmethod
    def _emit(message: str, mode: CheckMode) -> None:
        if mode is CheckMode.WARN:
            warnings.warn(message, stacklevel=3)
            return
        raise ValueError(message)


def time_guard(key: str, /, *, require_offset: int | None = None,
               require_not_current: bool = False, mark: bool = False,
               check_mode: CheckMode | None = None):
    """Check and optionally mark an object's time around a method.

    ``key`` names the object attribute holding its :class:`TimeMarker`.
    ``require_offset`` checks the marker at ``obj.time + require_offset``.
    The marker is set at ``obj.time`` only after the method returns.
    When ``CheckMode.IGNORE`` is resolved at decoration time, the original
    method is returned without checks or marking.
    """
    if not isinstance(key, str):
        raise TypeError(f"Invalid type of 'key': {type(key).__name__}, expected 'str'.")
    if not key:
        raise ValueError("'key' must not be empty.")
    if require_offset is not None and (
        not isinstance(require_offset, int) or isinstance(require_offset, bool)
    ):
        raise TypeError(f"Invalid type of 'require_offset': {type(require_offset).__name__}, "
                        f"expected 'int' or 'None'.")
    if not isinstance(require_not_current, bool):
        raise TypeError(f"Invalid type of 'require_not_current': "
                        f"{type(require_not_current).__name__}, expected 'bool'.")
    if not isinstance(mark, bool):
        raise TypeError(f"Invalid type of 'mark': {type(mark).__name__}, expected 'bool'.")

    mode = TimeMarker._resolve_mode(check_mode)
    if mode is CheckMode.IGNORE or (
        require_offset is None and not require_not_current and not mark
    ):
        return lambda func: func

    def decorator(func):
        @functools.wraps(func)
        def wrapper(obj, *args, **kwargs):
            marker = getattr(obj, key)
            if not isinstance(marker, TimeMarker):
                raise TypeError(f"Attribute '{key}' must be a 'TimeMarker', "
                                f"got '{type(marker).__name__}'.")
            t = obj.time

            if require_offset is not None:
                marker.require_at(t + require_offset, check_mode=mode)
            if require_not_current:
                marker.require_not_at(t, check_mode=mode)

            result = func(obj, *args, **kwargs)

            if mark:
                marker.mark(t)
            return result

        return wrapper

    return decorator
