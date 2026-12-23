"""Integer measures sum exactly as Int64, the others as Float64 (#14)."""

from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from child_mortality import cd_ceb_cube, iter_cd_ceb_cube, iter_ratio_cube, ratio_cube
from child_mortality.cli import _read_generic, main
from child_mortality.cube import NullMeasures, OnInvalid
from conftest import HOUSEHOLD_HEADER, WOMEN_HEADER, ratio_matches, write_csv

MAX = 2**63 - 1
INTEGERS = [
    pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Int128,
    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.UInt128,
]  # fmt: skip
AGE = "Age in 5-year groups"


def frame(num: list[Any], den: list[Any], dtype: pl.DataType | type[pl.DataType]) -> pl.DataFrame:
    return pl.DataFrame(
        {"g": ["x"] * len(num), "n": num, "d": den},
        schema={"g": pl.String, "n": dtype, "d": dtype},
    )


def cube_types(cube: pl.DataFrame) -> list[pl.DataType]:
    return [cube.schema[name] for name in ("numerator", "denominator", "ratio")]


@pytest.mark.parametrize("dtype", INTEGERS, ids=str)
def test_every_integer_width_sums_to_int64(dtype: type[pl.DataType]) -> None:
    """127 + 127 would wrap in the narrow type itself."""
    cube = ratio_cube(frame([127, 127], [127, 127], dtype), ["g"], "n", "d")
    assert cube_types(cube) == [pl.Int64, pl.Int64, pl.Float64]
    assert cube.row(0)[-3:-1] == (254, 254)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64, pl.Decimal(10, 2)], ids=str)
def test_float_and_decimal_measures_sum_to_float64(dtype: pl.DataType) -> None:
    value: Any = Decimal(1) if isinstance(dtype, pl.Decimal) else 1
    cube = ratio_cube(frame([value], [value], dtype), ["g"], "n", "d")
    assert cube_types(cube) == [pl.Float64, pl.Float64, pl.Float64]


@pytest.mark.parametrize("min_rows", [1, 2, 9])
def test_each_measure_has_its_own_type_with_or_without_cells(min_rows: int) -> None:
    data = pl.DataFrame({"g": ["x", "x"], "n": [1, 2], "d": [0.5, 0.5]})
    cube = ratio_cube(data, ["g"], "n", "d", min_rows=min_rows)
    assert cube_types(cube) == [pl.Int64, pl.Float64, pl.Float64]
    assert cube.is_empty() == (min_rows == 9)
    blocks = list(iter_ratio_cube(data, ["g"], "n", "d", min_rows=min_rows))
    assert [block.schema for block in blocks] == ([] if min_rows == 9 else [cube.schema])


def test_all_blocks_share_one_schema() -> None:
    data = pl.DataFrame({"a": ["x", "y"], "b": ["p", "p"], "n": [1, None], "d": [2, 3]})
    blocks = list(iter_ratio_cube(data, ["a", "b"], "n", "d", null_measures="zero"))
    assert len({tuple(block.schema.items()) for block in blocks}) == 1


def test_the_ratio_of_large_integers() -> None:
    num, den = 3 * 2**61 + 1, 2**62 + 3
    row = ratio_cube(frame([num], [den], pl.Int64), ["g"], "n", "d").row(0)
    assert row[-3:-1] == (num, den)
    assert ratio_matches(row[-1], float(Fraction(num, den)))


def test_ratio_is_null_only_for_a_zero_denominator() -> None:
    cube = ratio_cube(frame([1, 1], [2**61, -(2**61)], pl.Int64), ["g"], "n", "d")
    assert cube.row(0)[-2:] == (0, None)


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        ([MAX, 1], pl.Int64),
        ([-MAX, -1], pl.Int64),
        ([MAX, -1], pl.Int64),  # the sum fits, but a cell with only the first row is at the limit
        ([-(2**63)], pl.Int64),
        ([2**63], pl.UInt64),
        ([2**64 - 1], pl.UInt64),
        ([2**100], pl.Int128),
        ([-(2**127)], pl.Int128),
    ],
    ids=str,
)
def test_an_integer_too_large_to_sum_is_an_error(
    values: list[int], dtype: type[pl.DataType]
) -> None:
    data = frame(values, [1] * len(values), dtype)
    with pytest.raises(ValueError, match=r"^column 'n' is too large to sum exactly: .*Int64") as e:
        ratio_cube(data, ["g"], "n", "d")
    assert "\n" not in str(e.value)


@pytest.mark.parametrize("values", [[MAX], [MAX - 1, 1], [2**62, -(2**62 - 1)]])
def test_sums_up_to_the_int64_limit_are_exact(values: list[int]) -> None:
    """The last two make rows * largest pass the limit, so the data is added up to tell."""
    cube = ratio_cube(frame(values, values, pl.Int64), ["g"], "n", "d")
    assert cube["numerator"].to_list() == [sum(values)]


def test_a_dropped_row_does_not_count_towards_the_limit() -> None:
    data = pl.DataFrame({"g": ["x", "x"], "n": [MAX, MAX], "d": [1, None]})
    cube = ratio_cube(data, ["g"], "n", "d", null_measures="drop")
    assert cube["numerator"].to_list() == [MAX]


def cli(tmp_path: Path, rows: list[tuple[str, str]], *extra: str) -> int:
    path = write_csv(tmp_path / "in.csv", ("g", "n", "d"), [("x", n, d) for n, d in rows])
    argv = ["ratio-cube", str(path), "-d", "g", "--numerator", "n", "--denominator", "d"]
    return main([*argv, *extra])


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        (["+5", "-0", "007", "NA", ""], pl.Int64),
        (["1", "1.0"], pl.Float64),
        (["1", "1e3"], pl.Float64),
        (["1", "NaN"], pl.Float64),
        (["1", "-inf"], pl.Float64),
        (["NA", ""], pl.Float64),
        ([], pl.Float64),
        # the last value decides: the type is not guessed from a sample
        (["1"] * 20_000 + ["0.5"], pl.Float64),
    ],
    ids=lambda value: str(value)[:30],
)
def test_the_cli_type_comes_from_the_whole_column(
    tmp_path: Path, values: list[str], dtype: pl.DataType
) -> None:
    path = write_csv(tmp_path / "in.csv", ("n", "d"), [(value, "1") for value in values])
    schema = _read_generic(path, "n", "d").collect().schema
    assert schema["n"] == dtype
    assert schema["d"] == (pl.Int64 if values else pl.Float64)


def test_the_cli_writes_integer_sums_without_a_point(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli(tmp_path, [(str(2**53 + 1), "1.5"), ("1", "1.5")]) == 0
    assert capsys.readouterr().out.splitlines()[1].startswith(f"1,g,x,2,{2**53 + 2},3.0,")


@pytest.mark.parametrize("token", [str(2**63), str(-(2**63) - 1), "9" * 50])
def test_a_whole_number_outside_int64_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], token: str
) -> None:
    assert cli(tmp_path, [("1", "1"), (token, "1")]) == 2
    (line,) = capsys.readouterr().err.splitlines()
    assert line.startswith(
        "child-mortality: error: column 'n' has a whole number outside the Int64 range"
        " (first at row 2)"
    )


def test_the_cli_says_how_to_sum_what_is_too_large(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli(tmp_path, [(str(MAX), "1"), ("1", "1")]) == 2
    (line,) = capsys.readouterr().err.splitlines()
    assert "'n' is too large to sum exactly" in line
    assert "ratio-cube: write a value with a decimal point" in line
    assert cli(tmp_path, [(str(MAX), "1"), ("1.0", "1")]) == 0


@pytest.mark.parametrize("min_rows", ["1", "5"])
def test_an_empty_parquet_file_has_the_types_of_a_full_one(tmp_path: Path, min_rows: str) -> None:
    out = tmp_path / "out.parquet"
    assert cli(tmp_path, [("1", "0.5")], "--min-rows", min_rows, "-o", str(out)) == 0
    schema = pl.read_parquet_schema(out)
    assert [schema["numerator"], schema["denominator"]] == [pl.Int64, pl.Float64]
    assert pl.read_parquet(out).is_empty() == (min_rows == "5")


def survey(tmp_path: Path, *counts: tuple[str, str, str]) -> tuple[Path, Path]:
    women = [("1", "1", "30-34", *row) for row in counts]
    return (
        write_csv(tmp_path / "w.csv", WOMEN_HEADER, women),
        write_csv(tmp_path / "h.csv", HOUSEHOLD_HEADER, [("1", "1", "Urban", "40")]),
    )


@pytest.mark.parametrize("min_rows", [1, 9])
def test_cd_ceb_sums_are_int64(tmp_path: Path, min_rows: int) -> None:
    paths = survey(tmp_path, ("3", "1", "1"))
    cube = cd_ceb_cube(*paths, dimensions=[AGE], min_rows=min_rows)
    assert cube_types(cube) == [pl.Int64, pl.Int64, pl.Float64]
    assert len(list(iter_cd_ceb_cube(*paths, dimensions=[AGE], min_rows=min_rows))) == (
        min_rows == 1
    )


@pytest.mark.parametrize("min_rows", [1, 9])
@pytest.mark.parametrize(
    ("woman", "null_measures", "on_invalid", "types"),
    [
        (("NaN", "0", "0"), "error", "warn", [pl.Int64, pl.Float64]),
        (("3", "0", "inf"), "error", "warn", [pl.Float64, pl.Int64]),
        (("NaN", "0", "inf"), "error", "drop", [pl.Int64, pl.Int64]),
        (("NaN", "NA", "0"), "drop", "warn", [pl.Int64, pl.Int64]),  # left out as a null
        (("NaN", "NA", "0"), "zero", "warn", [pl.Int64, pl.Float64]),
    ],
)
def test_only_a_nan_or_infinite_count_that_is_kept_makes_a_float_sum(
    tmp_path: Path,
    min_rows: int,
    woman: tuple[str, str, str],
    null_measures: NullMeasures,
    on_invalid: OnInvalid,
    types: list[pl.DataType],
) -> None:
    cube = cd_ceb_cube(
        *survey(tmp_path, ("3", "1", "1"), woman),
        dimensions=[AGE],
        min_rows=min_rows,
        null_measures=null_measures,
        on_invalid=on_invalid,
    )
    assert cube_types(cube) == [*types, pl.Float64]


def test_a_dropped_nan_leaves_no_trace_in_the_other_counts(tmp_path: Path) -> None:
    """Neither the rounding of Float64 nor its text form in a dimension."""
    paths = survey(tmp_path, (str(2**53 + 1), "1", "1"), ("NaN", "NaN", "0"))
    sons = "Sons who have died"
    row = cd_ceb_cube(*paths, dimensions=[sons], on_invalid="drop").row(0)
    assert row[:-1] == (1, sons, "1", 1, 2, 2**53 + 1)


def test_a_policy_that_drops_every_woman_keeps_the_types(tmp_path: Path) -> None:
    cube = cd_ceb_cube(*survey(tmp_path, ("NaN", "0", "0")), dimensions=[AGE], on_invalid="drop")
    assert cube.is_empty()
    assert cube_types(cube) == [pl.Int64, pl.Int64, pl.Float64]


@pytest.mark.parametrize(("on_invalid", "total"), [("drop", "1.0"), ("warn", "NaN")])
def test_the_cli_type_does_not_depend_on_the_policies(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], on_invalid: str, total: str
) -> None:
    """As for a Float64 column given to ``ratio_cube``."""
    assert cli(tmp_path, [("1", "2"), ("nan", "2")], "--on-invalid", on_invalid) == 0
    assert capsys.readouterr().out.splitlines()[1].split(",")[4] == total


@pytest.mark.parametrize(
    "counts",
    [
        (str(MAX), "0", "0"),  # the births of the two women
        (str(MAX), str(2**62), "0"),  # Sons + Daughters, over the two women
    ],
)
def test_cd_ceb_counts_too_large_to_sum_are_an_error(
    tmp_path: Path, counts: tuple[str, str, str]
) -> None:
    paths = survey(tmp_path, counts, counts)
    with pytest.raises(ValueError, match="too large to sum exactly"):
        cd_ceb_cube(*paths, dimensions=[AGE])


def test_deaths_are_limited_together_not_each_alone(tmp_path: Path) -> None:
    """Each death column fits, but a woman's sons plus daughters would wrap."""
    paths = survey(tmp_path, ("0", str(2**62), str(2**62)))
    with pytest.raises(ValueError, match="columns 'Sons who have died' and 'Daughters who"):
        cd_ceb_cube(*paths, dimensions=[AGE], on_invalid="warn")


def test_deaths_are_not_limited_when_one_column_makes_their_sum_a_float(tmp_path: Path) -> None:
    paths = survey(tmp_path, *[("3", str(2**62), "NaN")] * 2)
    cube = cd_ceb_cube(*paths, dimensions=[AGE], on_invalid="warn")
    assert cube.schema["numerator"] == pl.Float64


@settings(max_examples=100, deadline=None)
@given(data=st.data())
def test_sums_near_the_limit_are_exact_or_refused(data: st.DataObject) -> None:
    """Every cell against Python's integers, in every integer type."""
    dtype = data.draw(st.sampled_from(INTEGERS))
    low, high = pl.select(low=dtype.min(), high=dtype.max()).row(0)
    near = (low, high, MAX, MAX - 1, -MAX, 2**62, -(2**62), 1, 0, -1)
    value = st.integers(low, high) | st.sampled_from([n for n in near if low <= n <= high])
    rows = data.draw(st.lists(st.tuples(st.sampled_from("xy"), value), min_size=1, max_size=5))
    groups, values = zip(*rows, strict=True)
    frame = pl.DataFrame({"g": groups, "n": values}, schema={"g": pl.String, "n": dtype})
    if sum(map(abs, values)) > MAX:
        with pytest.raises(ValueError, match="'n' is too large to sum exactly"):
            ratio_cube(frame, ["g"], "n", "n")
    else:
        cube = ratio_cube(frame, ["g"], "n", "n")
        exact = {g: sum(n for h, n in rows if h == g) for g in groups}
        assert dict(cube.select("g", "numerator").iter_rows()) == exact
