import pytest

from vates.global_conf import CheckMode
from vates.utils import TimeMarker, time_guard


class _StepObject:
    def __init__(self, *, time: int, marker: TimeMarker):
        self.time = time
        self.roll_marker = marker
        self.called = False

    @time_guard("roll_marker", require_offset=-1, mark=True, check_mode=CheckMode.RAISE)
    def advance(self) -> None:
        self.called = True


class _OncePerStep:
    def __init__(self, *, time: int, marker: TimeMarker):
        self.time = time
        self._time_marker = marker
        self.called = False

    @time_guard("_time_marker", require_not_current=True, mark=True, check_mode=CheckMode.RAISE)
    def update(self) -> None:
        self.called = True


class _Unchecked:
    def __init__(self):
        self.time = 0
        self._time_marker = TimeMarker()
        self.called = False

    @time_guard("_time_marker", require_offset=0, mark=True, check_mode=CheckMode.IGNORE)
    def update(self) -> None:
        self.called = True


def test_time_guard_checks_previous_step_and_marks_after_success():
    marker = TimeMarker(initial_time=0)
    item = _StepObject(time=1, marker=marker)

    item.advance()

    assert item.called
    assert marker.last == 1


def test_time_guard_does_not_run_when_required_step_is_missing():
    marker = TimeMarker()
    item = _StepObject(time=1, marker=marker)

    with pytest.raises(ValueError, match="Expected marker"):
        item.advance()

    assert not item.called
    assert marker.last != 1


def test_time_marker_tracks_only_the_most_recent_time():
    marker = TimeMarker(initial_time=0)
    marker.mark(1)

    assert marker.last == 1


def test_time_guard_prevents_duplicate_action_at_current_step():
    marker = TimeMarker(initial_time=0)
    item = _OncePerStep(time=1, marker=marker)

    item.update()
    with pytest.raises(ValueError, match="already set"):
        item.update()

    assert item.called
    assert marker.last == 1


def test_ignore_mode_skips_checks_and_tracking():
    item = _Unchecked()

    item.update()

    assert item.called
    assert item._time_marker.last is None
