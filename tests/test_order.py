"""Ordering in the dimension's own type, and of numbers read from CSV as text (#15)."""

from datetime import date, time, timedelta
from pathlib import Path

import polars as pl
import pytest

from child_mortality.cli import main
from child_mortality.cube import iter_ratio_cube, order_number_text, ratio_cube
from mock_helpers import write_text


def cube(values: pl.Series, *, min_rows: int = 1) -> pl.DataFrame:
    frame = pl.DataFrame({"g": values, "n": [1] * len(values), "d": [2] * len(values)})
    return ratio_cube(frame, ["g"], "n", "d", min_rows=min_rows)


@pytest.mark.parametrize("min_rows", [1, 2])
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_nan_is_one_cell_after_the_numbers_and_negative_zero_is_zero(
    dtype: pl.DataType, min_rows: int
) -> None:
    nan = float("nan")
    values = [nan, 10.0, None, -0.0, 0.0, 2.0, nan] * 2
    out = cube(pl.Series(values, dtype=dtype), min_rows=min_rows)
    assert out["g"].to_list() == ["0.0", "2.0", "10.0", "NaN", None]
    assert out["rows"].to_list() == [4, 2, 2, 4, 2]


def test_a_lone_negative_zero_is_written_as_zero() -> None:
    assert cube(pl.Series([-0.0]))["g"].to_list() == ["0.0"]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (
            pl.Series([date(2020, 1, 2), date(999, 1, 1)]),
            ["0999-01-01", "2020-01-02"],
        ),
        (pl.Series([True, False]), ["false", "true"]),
        (pl.Series([10, 9], dtype=pl.Decimal(10, 2)), ["9.00", "10.00"]),
        (pl.Series(["b", "c", "a"], dtype=pl.Categorical), ["a", "b", "c"]),
    ],
)
def test_other_types_sort_naturally(values: pl.Series, expected: list[str]) -> None:
    assert cube(values)["g"].to_list() == expected


def test_times_a_fraction_of_a_second_apart_stay_apart_and_look_different() -> None:
    values = pl.Series([time(1, 2, 3, 5), time(1, 2, 3), time(1, 2, 3, 4)])
    assert cube(values)["g"].to_list() == ["01:02:03", "01:02:03.000004", "01:02:03.000005"]


@pytest.mark.parametrize("values", [pl.Series([timedelta(1)]), pl.Series([[1]])])
def test_a_value_with_no_text_fails_in_the_call(values: pl.Series) -> None:
    frame = pl.DataFrame({"g": values, "n": [1], "d": [1]})
    with pytest.raises(pl.exceptions.InvalidOperationError):
        iter_ratio_cube(frame, ["g"], "n", "d")


def test_order_number_text_keeps_every_text_and_orders_equal_numbers_by_text() -> None:
    texts = ["10", "1.0", "-2", "1", None, "+3", "01", ".5"]
    frame = pl.LazyFrame({"g": texts}, schema={"g": pl.String})
    ordered = order_number_text(frame, ["g", "g", "absent"]).collect().sort("g", nulls_last=True)
    assert ordered["g"].to_list() == ["-2", ".5", "01", "1", "1.0", "+3", "10", None]


@pytest.mark.parametrize("other", ["x", "1e3", "NaN", "inf", " 1", "1,5"])
def test_order_number_text_leaves_a_column_with_other_text(other: str) -> None:
    frame = pl.LazyFrame({"g": ["10", "9", other], "h": [None, None, None]})
    out = order_number_text(frame.cast(pl.String), ["g", "h"])
    assert out.collect_schema() == pl.Schema({"g": pl.String, "h": pl.String})


@pytest.mark.parametrize("min_rows", ["1", "2"])
def test_cli_orders_a_number_column_by_number_and_keeps_its_text(
    min_rows: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = "".join(f"{v},1,2\n" * 2 for v in ("10", "9", "1.0", "", "01"))
    path = write_text(tmp_path / "in.csv", "g,n,d\n" + rows)
    argv = ["ratio-cube", str(path), "-d", "g", "--numerator", "n", "--denominator", "d"]
    assert main([*argv, "--min-rows", min_rows]) == 0
    cells = [line.split(",")[2] for line in capsys.readouterr().out.splitlines()[1:]]
    assert cells == ["01", "1.0", "9", "10", ""]
