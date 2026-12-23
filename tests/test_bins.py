"""Binning a numeric dimension into intervals (#15)."""

import csv
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from child_mortality.cli import main
from child_mortality.cube import iter_ratio_cube, ratio_cube
from child_mortality.survey import cd_ceb_cube
from conftest import DATA_DIR, needs_data
from mock_helpers import write_text

WATER = "Time to get to water source (minutes)"
EDGES = [0, 1, 15, 30, 60]
WATER_CELLS = ["[0, 1)", "[1, 15)", "[15, 30)", "[30, 60)", ">= 60", None]


def cube(values: pl.Series, edges: list[Any], **options: Any) -> pl.DataFrame:
    frame = pl.DataFrame({"g": values, "n": [1] * len(values), "d": [2] * len(values)})
    return ratio_cube(frame, ["g"], "n", "d", bins={"g": edges}, **options)


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64, pl.Decimal(10, 2), pl.String])
def test_intervals_are_left_closed_and_in_interval_order(dtype: pl.DataType) -> None:
    values = pl.Series([60, 0, None, -1, 14, 15, 1, 59, 500], dtype=pl.Int64).cast(dtype)
    out = cube(values, EDGES)
    assert out["g"].to_list() == ["< 0", *WATER_CELLS]
    assert out["rows"].to_list() == [1, 1, 2, 1, 1, 2, 1]


@pytest.mark.parametrize("min_rows", [1, 2])
def test_nan_has_its_own_cell_between_the_intervals_and_the_missing_one(min_rows: int) -> None:
    nan, inf = float("nan"), float("inf")
    values = pl.Series([nan, None, inf, -inf, 2.5] * 2, dtype=pl.Float64)
    out = cube(values, [2.5], min_rows=min_rows)
    assert out["g"].to_list() == ["< 2.5", ">= 2.5", "NaN", None]
    assert out["rows"].to_list() == [2, 4, 2, 2]


def test_a_float32_value_on_an_edge_is_in_the_interval_it_starts() -> None:
    out = cube(pl.Series([0.7], dtype=pl.Float32), [0.0, 0.7, 1e20])
    assert out["g"].to_list() == ["[0.7, 1e+20)"]


def test_a_float32_value_is_compared_with_the_edge_as_given() -> None:
    values = pl.Series([16777216.0], dtype=pl.Float32)
    assert cube(values, [16777217])["g"].to_list() == ["< 16777217"]


def test_labels_write_a_whole_edge_as_an_integer() -> None:
    values = pl.Series([1, 2, 3])
    assert cube(values, [2.0, 2.5])["g"].to_list() == ["< 2", "[2, 2.5)", ">= 2.5"]


def test_a_text_nan_has_its_own_cell() -> None:
    values = pl.Series(["nan", "NaN", "1", None])
    assert cube(values, [1])["g"].to_list() == [">= 1", "NaN", None]


@pytest.mark.parametrize("dtype", [pl.String, pl.Int64])
def test_a_dimension_named_like_a_pattern_can_be_binned(dtype: pl.DataType) -> None:
    name = "^a.*$"
    frame = pl.DataFrame({name: pl.Series([1, 20]).cast(dtype), "ab": ["x", "y"], "n": 1, "d": 2})
    out = ratio_cube(frame, [name, "ab"], "n", "d", max_dims=1, bins={name: [10]})
    assert out.to_series(2).to_list() == ["< 10", ">= 10", None, None]


@pytest.mark.parametrize("dtype", [pl.String, pl.Categorical, pl.Enum(["9", "10"])])
def test_text_that_reads_as_numbers_is_binned_by_number(dtype: pl.DataType) -> None:
    assert cube(pl.Series(["10", "9"], dtype=dtype), [10])["g"].to_list() == ["< 10", ">= 10"]


def test_an_all_missing_column_can_be_binned() -> None:
    assert cube(pl.Series([None, None]), [1])["g"].to_list() == [None]


@pytest.mark.parametrize(
    ("edges", "message"),
    [
        ([], "no bin edges"),
        ([1, 1], "strictly ascending"),
        ([2, 1], "strictly ascending"),
        ([0, float("nan")], "finite numbers"),
        ([float("inf")], "finite numbers"),
        ([True], "finite numbers"),
        (["1"], "finite numbers"),
        ([2**70], "finite numbers"),
    ],
)
def test_bad_edges(edges: list[Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        cube(pl.Series([1]), edges)


def test_bins_must_name_a_dimension() -> None:
    frame = pl.DataFrame({"g": [1], "h": [1], "n": [1], "d": [1]})
    with pytest.raises(ValueError, match="'h', which is not one of the dimensions"):
        iter_ratio_cube(frame, ["g"], "n", "d", bins={"h": [1]})
    with pytest.raises(ValueError, match="not one of the dimensions"):  # before any file is read
        cd_ceb_cube("absent.csv", "absent.csv", bins={"nope": [1]})


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (pl.Series(["1", "abc"]), "'g': 'abc' is not a number"),
        (pl.Series([True]), "cannot bin dimension 'g' of type Boolean"),
    ],
)
def test_a_value_that_is_no_number_cannot_be_binned(values: pl.Series, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        cube(values, [1])


@needs_data
@pytest.mark.parametrize("min_rows", [1, 30])
def test_binned_water_time_on_the_survey(min_rows: int) -> None:
    out = cd_ceb_cube(
        DATA_DIR / "women.csv",
        DATA_DIR / "household.csv",
        dimensions=[WATER],
        bins={WATER: EDGES},
        min_rows=min_rows,
    )
    assert out[WATER].to_list() == WATER_CELLS
    assert out["rows"].sum() == 8348


def argv(path: Path, *extra: str) -> list[str]:
    measures = ["--numerator", "n", "--denominator", "d"]
    return ["ratio-cube", str(path), "-d", "a=b,c", "-d", "h", *measures, *extra]


def test_cli_bins_repeat_and_split_on_the_last_equals_sign(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_text(tmp_path / "in.csv", '"a=b,c",h,n,d\n1,5,1,2\n20,7,1,2\n')
    assert main(argv(path, "--bin", "a=b,c=0,10", "--bin", "h=6.5", "--max-dims", "1")) == 0
    cells = [row[2:4] for row in csv.reader(capsys.readouterr().out.splitlines()[1:])]
    assert cells == [["[0, 10)", ""], [">= 10", ""], ["", "< 6.5"], ["", ">= 6.5"]]


def test_cli_writes_a_long_integer_edge_as_given(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_text(tmp_path / "in.csv", '"a=b,c",h,n,d\n1,5,1,2\n')
    assert main(argv(path, "--bin", "h=9007199254740993", "--max-dims", "1")) == 0
    assert capsys.readouterr().out.splitlines()[2].split(",")[3] == "< 9007199254740993"


@pytest.mark.parametrize("specs", [["nope=1"], ["h=2,1"], ["h=1", "h=2"]])
def test_cli_checks_the_bins_before_it_reads_the_file(
    specs: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    extra = [part for spec in specs for part in ("--bin", spec)]
    assert main(argv(Path("absent.csv"), *extra)) == 2
    error = capsys.readouterr().err
    assert "bin" in error
    assert "absent.csv" not in error


@needs_data
def test_cli_cd_ceb_bin(capsys: pytest.CaptureFixture[str]) -> None:
    files = ["--women", str(DATA_DIR / "women.csv"), "--households"]
    files.append(str(DATA_DIR / "household.csv"))
    assert main(["cd-ceb", *files, "-d", WATER, "--bin", f"{WATER}=0,1,15,30,60"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1 + len(WATER_CELLS)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--bin", "h"], "expected NAME=EDGE,EDGE,..."),
        (["--bin", "h=1,x"], "bin edge 'x' for 'h' is not a number"),
        (["--bin", "h="], "no bin edges for 'h'"),
        (["--bin", "h=2,1"], "strictly ascending"),
        (["--bin", "n=1"], "not one of the dimensions"),
        (["--bin", "h=1", "--bin", "h=2"], "--bin is given twice for 'h'"),
        (["--bin", "a=b,c=1"], "'q' is not a number"),
    ],
)
def test_cli_bad_bins_are_one_line_errors(
    extra: list[str], message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_text(tmp_path / "in.csv", '"a=b,c",h,n,d\nq,5,1,2\n')
    try:
        assert main(argv(path, *extra)) == 2
    except SystemExit as exc:  # argparse's own errors
        assert exc.code == 2
    error = capsys.readouterr().err
    assert error.startswith("child-mortality: error: ")
    assert message in error
    assert error.count("\n") == 1
