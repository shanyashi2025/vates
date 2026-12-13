"""Tests for the `ProjModelEngine` public contract: the 5-step usage flow,
`configure_run` defaulting, `run()` guard states, and the `bind_projection`
annotation contract."""

import gc
import logging
import warnings

import pandas as pd
import pytest

from vates import ProjModelEngine, ScalarVariable, TDimVariable


def _noop_projection(model: ProjModelEngine):
    pass


class TestConstruction:
    def test_slug_and_description(self, make_engine):
        m = make_engine(slug="my_model", description="my description")
        assert m.SLUG == "my_model"
        assert m._description == "my description"

    def test_engine_no_config_yet(self, make_engine):
        m = make_engine()
        assert not hasattr(m, "_run_config")
        assert m.runlog == {}


class TestConfigureRun:
    def test_double_configure_raises(self, make_engine):
        m = make_engine()
        m.configure_run(
            start_year=2026, end_year=2027, workspace_directory="C:\\work",
            results_directory="res")
        with pytest.raises(ValueError):
            m.configure_run(start_year=2026, end_year=2027)

    def test_default_end_year_equals_start_year(self, make_engine, tmp_path):
        m = make_engine()
        m.configure_run(start_year=2026, workspace_directory=str(tmp_path))
        assert m.END_YEAR == 2026
        assert m.START_YEAR == 2026

    def test_default_end_month_12(self, make_engine, tmp_path):
        m = make_engine()
        m.configure_run(start_year=2026, end_year=2027, workspace_directory=str(tmp_path))
        assert m.START_MONTH == 12
        assert m.END_MONTH == 12
        assert m.MAX_T == 12  # 2026-12 .. 2027-12

    def test_start_year_none_raises(self, make_engine):
        m = make_engine()
        with pytest.raises(ValueError):
            m.configure_run(start_year=None)

    def test_full_config_read_back(self, make_engine, tmp_path):
        m = make_engine()
        m.configure_run(
            start_year=2026, start_month=3, end_year=2028, end_month=6,
            scenario="esg", workspace_directory=str(tmp_path),
            results_directory="out")
        assert m.START_DATE == pd.Period("2026-03", freq="M")
        assert m.END_DATE == pd.Period("2028-06", freq="M")
        assert m.SCENARIO == "esg"
        assert m.MAX_T == 27


class TestRunGuardStates:
    def test_unbound_raises(self, make_engine):
        m = make_engine()
        with pytest.raises(ValueError, match="has not been bound"):
            m.run()

    def test_bound_but_unconfigured_raises(self, make_engine):
        m = make_engine()
        m.bind_projection(_noop_projection)
        with pytest.raises(ValueError, match="has not been set"):
            m.run()

    def test_runs_t_0_to_max_t(self, make_configured, tmp_path):
        seen = []

        def proj(model: ProjModelEngine):
            seen.append((model.time, model.period))

        m = make_configured(tmp_path)
        m.bind_projection(proj)
        m.run()
        assert len(seen) == m.MAX_T + 1
        assert seen[0] == (0, m.START_DATE)
        assert seen[-1] == (m.MAX_T, m.END_DATE)
        # lockstep: t and (period - START_DATE) stay consistent all the way
        for t, p in seen:
            assert (p - m.START_DATE).n == t

    def test_runlog_has_execution_success(self, make_configured, tmp_path):
        m = make_configured(tmp_path)
        m.bind_projection(_noop_projection)
        m.run()
        runlog = m.runlog
        assert runlog["execution"]["success"] is True
        assert runlog["model"]["slug"] == m.SLUG


class TestBindProjection:
    def test_return_self(self, make_engine):
        m = make_engine()
        assert m.bind_projection(_noop_projection) is m

    def test_no_arg_rejected(self, make_engine):
        def proj():
            pass

        m = make_engine()
        with pytest.raises(ValueError, match="has no argument"):
            m.bind_projection(proj)
        assert not hasattr(m, "_projection")

    def test_annotated_function_bound_and_invoked_explicitly(self, make_configured, tmp_path):
        called_with_self = []

        def proj(model: ProjModelEngine):
            called_with_self.append(model)

        m = make_configured(tmp_path)
        m.bind_projection(proj)
        m.run()
        assert len(called_with_self) == m.MAX_T + 1
        assert all(m_ is m for m_ in called_with_self)

    def test_double_bind_raises(self, make_engine):
        m = make_engine()
        m.bind_projection(_noop_projection)
        with pytest.raises(ValueError, match="already bound"):
            m.bind_projection(_noop_projection)

    def test_non_callable_raises(self, make_engine):
        m = make_engine()
        with pytest.raises(ValueError, match="un-callable"):
            m.bind_projection(42)

    def test_class_raises(self, make_engine):
        m = make_engine()
        with pytest.raises(ValueError, match="Cannot bind a class"):
            m.bind_projection(ProjModelEngine)

    def test_annotated_with_unresolved_hint_raises(self, make_engine):
        m = make_engine()
        # a string/forward annotation referencing a name importable nowhere
        def proj(model: "TotallyUndefinedType"):
            pass

        with pytest.raises(ValueError, match="cannot be resolved"):
            m.bind_projection(proj)


class TestBindProjectionIssubclassSemantics:
    """The engine's annotation check uses `issubclass(type(self), annotated)`,
    so a base-typed engine can be bound with a function annotated with the base
    type, and a subclass-typed engine with the base type. A function annotated
    with a *subclass* cannot be bound to the base engine."""

    def test_subclass_annotated_cannot_bind_to_base(self, make_engine):
        class SubEngine(ProjModelEngine):
            pass

        def proj(model: SubEngine):
            pass

        m = make_engine()
        with pytest.raises(ValueError, match="not a subclass"):
            m.bind_projection(proj)

    def test_base_annotated_can_bind_to_subclass(self, tmp_path):
        class SubEngine(ProjModelEngine):
            pass

        def proj(model: ProjModelEngine):
            pass

        m = SubEngine(slug="sub")
        m.configure_run(start_year=2026, end_year=2027, workspace_directory=str(tmp_path))
        m.bind_projection(proj)
        m.run()  # executes fine

    def test_unannotated_first_arg_raises(self, make_engine):
        def proj(model):
            pass

        m = make_engine()
        with pytest.raises(ValueError, match="must annotate"):
            m.bind_projection(proj)


class TestFileSearch:
    """`get_filepath` / `read_csv` resolve filenames across `input_directories` (first wins)."""

    @staticmethod
    def _configured(make_engine, tmp_path, input_dirs):
        m = make_engine(slug="fs")
        # all `apply_default_if_none` arguments are explicit -> no default-fill warning
        m.configure_run(
            start_year=2026, start_month=12, end_year=2027, end_month=12,
            workspace_directory=str(tmp_path),
            results_directory="res",
            input_directories=input_dirs,
        )
        return m

    def test_first_match_wins(self, make_engine, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        (tmp_path / "a" / "f.csv").write_text("x\n1\n", encoding="utf-8")
        (tmp_path / "b" / "f.csv").write_text("x\n2\n", encoding="utf-8")
        m = self._configured(make_engine, tmp_path, ["a", "b"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert m.get_filepath("f.csv") == (tmp_path / "a" / "f.csv").resolve()
            df = m.read_csv("f.csv")
        assert df["x"].tolist() == [1]

    def test_no_warning_when_unique(self, make_engine, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "a" / "only.csv").write_text("x\n1\n", encoding="utf-8")
        m = self._configured(make_engine, tmp_path, ["a"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert m.get_filepath("only.csv") == (tmp_path / "a" / "only.csv").resolve()

    def test_absolute_path_passthrough(self, make_engine, tmp_path):
        (tmp_path / "a").mkdir()
        target = tmp_path / "a" / "abs.csv"
        target.write_text("x\n1\n", encoding="utf-8")
        m = self._configured(make_engine, tmp_path, ["a"])
        assert m.get_filepath(str(target)) == target

    def test_missing_returns_none(self, make_engine, tmp_path):
        (tmp_path / "a").mkdir()
        m = self._configured(make_engine, tmp_path, ["a"])
        assert m.get_filepath("missing.csv") is None

    def test_read_missing_raises_or_returns_default(self, make_engine, tmp_path):
        (tmp_path / "a").mkdir()
        m = self._configured(make_engine, tmp_path, ["a"])
        with pytest.raises(FileNotFoundError):
            m.read_csv("missing.csv")
        assert m.read_csv("missing.csv", default=None) is None
        df = pd.DataFrame()
        assert m.read_csv("missing.csv", default=df) is df

    def test_search_result_is_cached(self, make_engine, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "a" / "f.csv").write_text("x\n1\n", encoding="utf-8")
        m = self._configured(make_engine, tmp_path, ["a"])
        m.get_filepath("f.csv")
        cached = m._filepath_cache["f.csv"]
        assert cached == (tmp_path / "a" / "f.csv").resolve()


class TestSetattrGuard:
    def test_init_assignments_pass_before_initialized(self):
        # `_initialized` is armed at the end of `__init__`, so internal names
        # assigned during construction do not trip the guard.
        m = ProjModelEngine(slug="g", description="d")
        assert m._slug == "g"

    def test_overwrite_class_member_raises(self, make_configured, tmp_path):
        m = make_configured(tmp_path)
        with pytest.raises(AttributeError, match="protected member"):
            m.MAX_T = 99  # class-level members are read-only once armed

    def test_add_underscore_member_raises(self, make_configured, tmp_path):
        m = make_configured(tmp_path)
        with pytest.raises(AttributeError, match="private member"):
            m._foo = 1

    def test_add_public_member_allowed_and_traced(self, make_configured, tmp_path):
        m = make_configured(tmp_path, logging_level=logging.DEBUG)
        m.user_value = 123
        assert m.user_value == 123
        assert any("Add member" in msg for msg in m._handler.logs)

    def test_property_setters_still_reachable(self, make_configured, tmp_path):
        m = make_configured(tmp_path)
        m.time = 3  # a property with an `fset` passes through the guard
        assert m.time == 3


class TestAttachProjVariable:

    def test_attach_proj_variable(self, make_configured, tmp_path):
        m = make_configured(tmp_path)
        assert len(m.proj_variables) == 0
        v1 = ScalarVariable("const", owner="owner", tag="tag")
        v2 = TDimVariable("tdim", owner="owner", tag="tag", max_t=m.MAX_T)
        m.attach_proj_variable(v1)
        m.attach_proj_variable(v2)
        assert len(m.proj_variables) == 2
        assert v1 in m.proj_variables
        assert v2 in m.proj_variables

    def test_duplicate_attach_ignored_silently(self, make_configured, tmp_path):
        m = make_configured(tmp_path)
        assert len(m.proj_variables) == 0
        v = ScalarVariable("const", owner="owner", tag="tag")
        m.attach_proj_variable(v)
        assert len(m.proj_variables) == 1
        m.attach_proj_variable(v)
        assert len(m.proj_variables) == 1

    def test_filter_without_include_or_exclude_warns_and_keeps_all(self, make_configured, tmp_path):
        m = make_configured(tmp_path)
        variables = [
            ScalarVariable("const_a", owner="owner", tag="tag_a"),
            ScalarVariable("const_b", owner="owner", tag="tag_b"),
        ]
        for variable in variables:
            m.attach_proj_variable(variable)

        with pytest.warns(UserWarning, match="Neither 'include' nor 'exclude'"):
            filtered = m._proj_variable_mgr.filter({})

        assert filtered == variables

    def test_filter_with_include_and_exclude_warns_and_uses_include(self, make_configured, tmp_path):
        m = make_configured(tmp_path)
        variables = [
            ScalarVariable("const_a", owner="owner", tag="tag_a"),
            ScalarVariable("const_b", owner="owner", tag="tag_b"),
        ]
        for variable in variables:
            m.attach_proj_variable(variable)

        with pytest.warns(UserWarning, match="Both 'include' and 'exclude'"):
            filtered = m._proj_variable_mgr.filter({"include": ["tag_a"], "exclude": ["tag_a"]})

        assert filtered == [variables[0]]

    @pytest.mark.parametrize("bad", [42, "foo", 3.14])
    def test_wrong_type_rejected(self, make_configured, tmp_path, bad):
        m = make_configured(tmp_path)
        assert len(m.proj_variables) == 0
        with pytest.raises(TypeError):
            m.attach_proj_variable(bad)
        assert len(m.proj_variables) == 0

    def test_rmatmul(self, make_configured, tmp_path):
        m = make_configured(tmp_path)
        assert len(m.proj_variables) == 0
        v1 = ScalarVariable("const", owner="owner", tag="tag")
        v2 = v1 @ m
        assert v2 is v1
        assert len(m.proj_variables) == 1
        m.attach_proj_variable(v1)
        assert len(m.proj_variables) == 1
        v3 = ScalarVariable("const", owner="owner", tag="tag") @ m
        assert len(m.proj_variables) == 2

    def test_wrong_matmul(self, make_configured, tmp_path):
        m = make_configured(tmp_path)
        v = ScalarVariable("const", owner="owner", tag="tag")
        with pytest.raises(TypeError, match="unsupported operand"):
            m @ v
        with pytest.raises(TypeError, match="unsupported operand"):
            m @= v

    def test_dead_variable_dropped_automatically(self, make_configured, tmp_path):
        m = make_configured(tmp_path)
        dead = ScalarVariable("const", owner="owner", tag="tag") @ m
        live = [ScalarVariable("const", owner="owner", tag="tag") @ m for _ in range(4)]
        assert len(m.proj_variables) == 5

        del dead
        gc.collect()
        assert len(m.proj_variables) == 4
        assert len(m._proj_variable_mgr._proj_variables) == 5

        m.attach_proj_variable(ScalarVariable("const", owner="owner", tag="tag"))
        gc.collect()
        assert len(m.proj_variables) == 4
        assert len(m._proj_variable_mgr._proj_variables) == 6

        m._proj_variable_mgr.clear_dead()
        assert len(m._proj_variable_mgr._proj_variables) == 4
