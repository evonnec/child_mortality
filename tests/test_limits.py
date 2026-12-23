"""The limits on the number of cuts and cells, and the progress of the walk (#8)."""

import itertools
import logging
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from child_mortality import cd_ceb_cube, ratio_cube
from child_mortality.cli import _build_parser, main
from child_mortality.survey import DIMENSIONS
from conftest import DATA_DIR, NO_DATA, needs_data
from mock_helpers import observe, run_cli, write_text

# a and b each have one value in three rows and another in one, so min_rows=2 prunes some cells
FRAME = pl.DataFrame(
    {"a": ["x", "x", "x", "y"], "b": ["p", "p", "p", "q"], "num": [1, 0, 1, 1], "den": [2, 2, 2, 2]}
)
DIMS = ["a", "b"]
SURVEY = (DATA_DIR / "women.csv", DATA_DIR / "household.csv")


def cube(**kwargs: Any) -> pl.DataFrame:
    return ratio_cube(FRAME, DIMS, "num", "den", **kwargs)


def small_csv(tmp_path: Path) -> list[str]:
    path = write_text(tmp_path / "s.csv", FRAME.write_csv())
    measures = ["--numerator", "num", "--denominator", "den"]
    return ["ratio-cube", str(path), "-d", "a", "-d", "b", *measures]


def test_cli_default_limits() -> None:
    args = _build_parser().parse_args(["cd-ceb", "--women", "w", "--households", "h"])
    assert (args.max_cuts, args.max_cells, args.verbose) == (100_000, 10_000_000, False)


def test_a_cube_at_the_limits_is_returned_and_one_over_is_refused() -> None:
    whole = cube()  # 3 cuts of 2 cells each
    assert cube(max_cuts=3, max_cells=6).equals(whole)
    with observe() as work, pytest.raises(ValueError) as error:
        cube(max_cuts=2)
    assert str(error.value) == (
        "max_dims=2 over 2 dimensions gives 3 cuts, more than max_cuts=2; lower max_dims"
        " (--max-dims), raise min_rows (--min-rows) or raise max_cuts (--max-cuts)"
    )
    assert work.rollup_calls == 0
    with observe() as work, pytest.raises(ValueError) as error:
        cube(max_cells=3)
    assert str(error.value) == (
        "stopped at 4 cells after 2 cuts, more than max_cells=3; raise min_rows (--min-rows),"
        " lower max_dims (--max-dims) or raise max_cells (--max-cells)"
    )
    assert work.rollup_calls == 2  # the third cut is never rolled up


def test_a_cut_that_alone_passes_the_limit_is_not_sorted_or_formatted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_work(*_: object) -> pl.DataFrame:
        raise AssertionError("the cut was sorted or formatted")

    monkeypatch.setattr("child_mortality.cube._order_cells", no_work)
    monkeypatch.setattr("child_mortality.cube._format_cells", no_work)
    with pytest.raises(ValueError, match="stopped at 2 cells after 1 cut, more than max_cells=1;"):
        cube(max_cells=1)


def test_the_cut_count_follows_max_dims() -> None:
    assert cube(max_dims=1, max_cuts=2)["cut"].unique().len() == 2
    with pytest.raises(ValueError, match="max_dims=1 over 2 dimensions gives 2 cuts"):
        cube(max_dims=1, max_cuts=1)


def test_with_min_rows_the_walk_counts_the_kept_cuts() -> None:
    # every cut keeps one cell at min_rows=2, and none at min_rows=4
    assert cube(min_rows=2, max_cuts=3, max_cells=3).height == 3
    with observe() as work, pytest.raises(ValueError) as error:
        cube(min_rows=2, max_cuts=1)
    assert str(error.value) == (
        "stopped at 2 cuts with a frequent cell, more than max_cuts=1; raise min_rows"
        " (--min-rows), lower max_dims (--max-dims) or raise max_cuts (--max-cuts)"
    )
    assert work.rollup_calls == 2
    with pytest.raises(ValueError, match="stopped at 3 cells after 3 cuts"):
        cube(min_rows=2, max_cells=2)
    assert cube(min_rows=4, max_cuts=1, max_cells=1).is_empty()


@pytest.mark.parametrize("name", ["max_cuts", "max_cells"])
@pytest.mark.parametrize("value", [0, 1.5, True, "3"])
def test_a_limit_is_a_positive_integer(name: str, value: Any) -> None:
    with pytest.raises(ValueError, match=f"^{name} must be (an integer|at least 1), got "):
        cube(**{name: value})


class IndexOnly:
    """An integer that is not an ``int``, as a NumPy integer is (NumPy is not installed here)."""

    def __index__(self) -> int:
        return 2


@pytest.mark.parametrize("name", ["max_dims", "min_rows", "max_cuts", "max_cells"])
def test_an_integer_of_another_type_is_refused_with_the_way_out(name: str) -> None:
    message = f"^{name} must be a Python int, got .*IndexOnly; pass int\\(2\\) instead$"
    with pytest.raises(ValueError, match=message):
        cube(**{name: IndexOnly()})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dimensions": ["a", "a", "b"]}, "duplicate dimensions"),
        ({"max_dims": 3}, "max_dims must be between"),
        ({"max_dims": "2"}, "max_dims must be an integer"),
        ({"min_rows": 0}, "min_rows must be at least 1"),
    ],
)
def test_a_wrong_argument_is_reported_before_the_cut_count(
    kwargs: dict[str, Any], match: str
) -> None:
    arguments: dict[str, Any] = {"dimensions": DIMS, "max_cuts": 1, **kwargs}
    with pytest.raises(ValueError, match=match):
        ratio_cube(FRAME, numerator="num", denominator="den", **arguments)
    if not DATA_DIR.is_dir():
        pytest.skip(NO_DATA)
    # here the cuts are counted first, before the files are read
    arguments["dimensions"] = [DIMENSIONS["ab".index(d)] for d in arguments["dimensions"]]
    with pytest.raises(ValueError, match=match):
        cd_ceb_cube(*SURVEY, **arguments)


def test_too_many_cuts_are_refused_before_the_survey_files_are_read(tmp_path: Path) -> None:
    missing = tmp_path / "absent.csv"
    with pytest.raises(ValueError, match="gives 511 cuts, more than max_cuts=510"):
        cd_ceb_cube(missing, missing, max_cuts=510)


def test_too_many_cuts_are_refused_before_the_cli_reads_its_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["ratio-cube", str(tmp_path / "absent.csv"), "-d", "a", "--numerator", "num"]
    assert main([*argv, "--denominator", "den", "-d", "b", "--max-cuts", "2"]) == 2
    assert "gives 3 cuts" in capsys.readouterr().err


def test_cli_max_cuts_reaches_the_walk(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = run_cli([*small_csv(tmp_path), "--min-rows", "2", "--max-cuts", "1"], capsys)
    assert (run.rc, run.out) == (2, "")
    assert run.err.startswith("child-mortality: error: stopped at 2 cuts with a frequent cell")


@needs_data
def test_survey_limits_reach_the_walk() -> None:
    with pytest.raises(ValueError, match="max_cells=10"):
        cd_ceb_cube(*SURVEY, max_dims=1, max_cells=10)
    with pytest.raises(ValueError, match="stopped at 2 cuts"):
        cd_ceb_cube(*SURVEY, max_dims=1, min_rows=2, max_cuts=1)


@pytest.mark.parametrize("name", ["out.csv", "out.parquet"])
def test_a_run_over_max_cells_leaves_no_output_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    argv = [*small_csv(tmp_path), "--max-cells", "3", "-o", str(out / name)]
    run = run_cli(argv, capsys)
    assert run.rc == 2
    assert run.out == ""
    assert run.err.startswith("child-mortality: error: stopped at 4 cells")
    assert run.err.count("\n") == 1
    assert list(out.iterdir()) == []


def progress(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if hasattr(r, "progress")]


def fake_clock(monkeypatch: pytest.MonkeyPatch, step: float) -> None:
    """Every reading is ``step`` seconds after the one before."""
    ticks = itertools.count(step=step)
    monkeypatch.setattr("child_mortality.cube.monotonic", lambda: next(ticks))


def test_progress_has_one_line_per_cut_size_and_a_total(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_clock(monkeypatch, 0.5)
    with caplog.at_level(logging.INFO, "child_mortality"):
        cube(min_rows=2)
    assert progress(caplog) == [
        "cuts of size 1: 2 examined, 2 kept, 2 cells",
        "cuts of size 2: 1 examined, 1 kept, 1 cells",
        "cuts in total: 3 examined, 3 kept, 3 cells, 2.0 s elapsed",
    ]


def test_an_examined_cut_without_a_frequent_cell_is_not_kept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    frame = pl.DataFrame({"a": ["x", "x"], "b": ["p", "q"], "num": [1, 1], "den": [1, 1]})
    with caplog.at_level(logging.INFO, "child_mortality"):
        ratio_cube(frame, DIMS, "num", "den", min_rows=2)
    size, total = progress(caplog)  # (a, b) is ruled out: b has no frequent cell
    assert size == "cuts of size 1: 2 examined, 1 kept, 1 cells"
    assert total.startswith("cuts in total: 2 examined, 1 kept, 1 cells, ")


def test_a_running_line_appears_only_every_few_seconds(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_clock(monkeypatch, 3.0)  # a line is due at the second roll-up, at 6 s, not at the third
    with caplog.at_level(logging.INFO, "child_mortality"):
        cube()
    running = [line for line in progress(caplog) if line.startswith("cuts so far")]
    assert running == ["cuts so far: 2 examined, 2 kept, 4 cells, 6.0 s elapsed"]


def test_an_empty_cube_still_reports_its_total(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, "child_mortality"):
        cube(min_rows=5)
    (line,) = progress(caplog)
    assert line.startswith("cuts in total: 0 examined, 0 kept, 0 cells, ")


def test_nothing_is_timed_when_info_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_clock() -> float:
        raise AssertionError("the clock was read")

    monkeypatch.setattr("child_mortality.cube.monotonic", no_clock)
    assert cube().height == 6


@pytest.mark.parametrize("flags", [[], ["-v"], ["--report"], ["-v", "--report"]])
def test_each_flag_shows_only_its_own_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: list[str]
) -> None:
    run = run_cli([*small_csv(tmp_path), *flags], capsys)
    assert run.rc == 0
    labels = {line.split(": ")[1] for line in run.err.splitlines()}
    assert labels == {{"-v": "progress", "--report": "report"}[f] for f in flags}


@pytest.mark.parametrize(("limit", "rc"), [("6", 0), ("5", 2)])
def test_the_flags_leave_the_logger_as_it_was(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    limit: str,
    rc: int,
) -> None:
    logger = logging.getLogger("child_mortality")
    caplog.set_level(logging.ERROR, logger.name)  # a level the command line never sets itself
    handlers = list(logger.handlers)
    argv = [*small_csv(tmp_path), "-v", "--report", "--max-cells", limit]
    assert run_cli(argv, capsys).rc == rc
    assert (logger.level, logger.handlers) == (logging.ERROR, handlers)
