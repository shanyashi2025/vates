"""Tests for projection result serialization: `.proj.csv` writing and `proj_result`
reading, plus the write toggles.

These tests need real bound projections, so they build a minimal model inline.
"""

import json

import pandas as pd
import pytest

from vates import ProjModelEngine, ScalarVariable, TDimVariable, proj_result
from vates.global_conf import CheckMode


def _noop_projection(model: ProjModelEngine):
    pass


class TestWriteToggles:
    def test_runlog_written_by_default(self, tmp_path):
        m = ProjModelEngine(slug="m")
        m.configure_run(start_year=2026, end_year=2027, workspace_directory=str(tmp_path),
                        results_directory="res")
        m.bind_projection(_noop_projection)
        m.run()
        assert (tmp_path / "res" / "m.runlog.json").is_file()

    def test_no_runlog_when_disabled(self, tmp_path):
        m = ProjModelEngine(slug="m")
        m.configure_run(start_year=2026, end_year=2027, workspace_directory=str(tmp_path),
                        results_directory="res", write_runlog=False)
        m.bind_projection(_noop_projection)
        m.run()
        assert not (tmp_path / "res" / "m.runlog.json").exists()

    def test_runlog_json_content(self, tmp_path):
        m = ProjModelEngine(slug="m")
        m.configure_run(start_year=2026, end_year=2027, workspace_directory=str(tmp_path),
                        results_directory="res")
        m.bind_projection(_noop_projection)
        m.run()
        runlog = m.runlog
        assert runlog["model"]["slug"] == "m"
        assert runlog["execution"]["success"] is True
        assert "configuration" in runlog

    def test_logger_messages_written_to_runlog_json(self, tmp_path):
        m = ProjModelEngine(slug="logger_messages")
        m.configure_run(start_year=2026, end_year=2027, workspace_directory=str(tmp_path),
                        results_directory="res")

        def proj(model: ProjModelEngine):
            model.logger.warning("test logger message")

        m.bind_projection(proj)
        m.run()

        runlog_path = tmp_path / "res" / "logger_messages.runlog.json"
        messages = json.loads(runlog_path.read_text(encoding="utf-8"))["messages"]
        assert any("test logger message" in message for message in messages)

    def test_check_mode_logger_messages_written_to_runlog_json(self, tmp_path):
        m = ProjModelEngine(slug="check_mode_logger")
        m.configure_run(start_year=2026, end_year=2027, workspace_directory=str(tmp_path),
                        results_directory="res")

        def proj(model: ProjModelEngine):
            CheckMode.WARN.emit("test check mode message", logger=model.logger)

        m.bind_projection(proj)
        m.run()

        runlog_path = tmp_path / "res" / "check_mode_logger.runlog.json"
        messages = json.loads(runlog_path.read_text(encoding="utf-8"))["messages"]
        assert any("test check mode message" in message for message in messages)


def _bind_write_project(make_configured, tmp_path, slug="m"):
    m = make_configured(tmp_path, slug=slug)

    def proj(model: ProjModelEngine):
        model.const[...] = 7.0
        model.tdim[model.time] = float(model.time)

    m.bind_projection(proj)
    m.const = ScalarVariable("const", owner="owner", tag="tag") @ m
    m.tdim = TDimVariable("tdim", owner="owner", tag="tag", max_t=m.MAX_T) @ m
    m.run()
    return m


class TestProjResultWrite:
    def test_proj_csv_written_and_readable(self, make_configured, tmp_path):
        m = _bind_write_project(make_configured, tmp_path)
        csv_path = tmp_path / "results" / "base" / "m.proj.csv"
        assert csv_path.is_file()
        raw = pd.read_csv(csv_path)
        # header: owner, variable, tag, constant, then one YYYYMM column per month
        assert list(raw.columns[:4]) == ["owner", "variable", "tag", "constant"]
        assert "202612" in raw.columns  # START_DATE month
        assert "202812" in raw.columns  # END_DATE month

    def test_full_dataframe(self, make_configured, tmp_path):
        m = _bind_write_project(make_configured, tmp_path)
        df = proj_result(results_directory=tmp_path / "results" / "base", slug="m")
        assert set(df.index.names) == {"owner", "variable"}
        assert df.loc[("owner", "const"), "constant"] == 7.0

    def test_single_cell_with_date(self, make_configured, tmp_path):
        m = _bind_write_project(make_configured, tmp_path)
        val = proj_result(results_directory=tmp_path / "results" / "base", slug="m",
                          owner="owner", variable="tdim", date=202703)
        # t = 3 (2026-12 + 3 = 2027-03); model writes float(t)
        assert val == 3.0

    def test_single_cell_without_date_uses_const(self, make_configured, tmp_path):
        m = _bind_write_project(make_configured, tmp_path)
        val = proj_result(results_directory=tmp_path / "results" / "base", slug="m", owner="owner", variable="const")
        assert val == 7.0

    def test_missing_required_args_raises(self, make_configured, tmp_path):
        m = _bind_write_project(make_configured, tmp_path)
        with pytest.raises(IndexError, match="Missing"):
            proj_result(results_directory=tmp_path / "results" / "base", slug="m", owner="owner")  # no variable

    def test_missing_row_raises_lookup(self, make_configured, tmp_path):
        m = _bind_write_project(make_configured, tmp_path)
        with pytest.raises(LookupError):
            proj_result(results_directory=tmp_path / "results" / "base", slug="m", owner="owner", variable="nope")

    def test_no_proj_csv_when_disabled(self, make_configured, tmp_path):
        m = make_configured(tmp_path, slug="m", scenario="base")
        # rebuild with enable_write_proj_result disabled
        m2 = ProjModelEngine(slug="m")
        m2.configure_run(start_year=2026, end_year=2028, workspace_directory=str(tmp_path),
                         results_directory="results/base", write_proj_result=False)
        m2.const = ScalarVariable("const", owner="owner", tag="tag") @ m2

        def proj(model: ProjModelEngine):
            model.const[...] = 7.0

        m2.bind_projection(proj)
        m2.run()
        assert not (tmp_path / "results" / "base" / "m.proj.csv").exists()