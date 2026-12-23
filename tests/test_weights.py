"""Sample weights: ``weight=`` / ``--weight`` and ``weighted=`` / ``--weighted`` (#17)."""

import csv
import io
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from child_mortality.cli import main
from child_mortality.cube import NullMeasures, OnInvalid, iter_ratio_cube, ratio_cube
from child_mortality.survey import WEIGHT, cd_ceb_cube
from conftest import (
    DATA_DIR,
    HOUSEHOLD_HEADER,
    RATIO_REL_TOL,
    WOMEN_HEADER,
    assert_matches_oracle,
    naive_cube,
    needs_data,
    ratio_matches,
    write_indexed_csv,
)
from mock_helpers import csv_text, write_text

WOMEN, HOUSEHOLDS = DATA_DIR / "women.csv", DATA_DIR / "household.csv"
AGE = "Age in 5-year groups"
SCHEMA = ["cut_size", "cut", "g", "rows", "weight_sum", "numerator", "denominator", "ratio"]


def frame(weights: Sequence[Any], **columns: Sequence[Any]) -> pl.DataFrame:
    """Rows of group "a" with ``num`` 1, 2, 3... and ``den`` 10, unless ``columns`` says else."""
    n = len(weights)
    data = {"g": ["a"] * n, "num": list(range(1, n + 1)), "den": [10] * n}
    return pl.DataFrame({**data, **columns, "w": weights}, strict=False)


def weighted(data: pl.DataFrame, **options: Any) -> pl.DataFrame:
    return ratio_cube(data, ["g"], "num", "den", weight="w", **options)


def sums(cube: pl.DataFrame) -> list[tuple[Any, ...]]:
    return cube.select("rows", "weight_sum", "numerator", "denominator").rows()


def total_ratio(cube: pl.DataFrame) -> float:
    """The ratio over every row of a one-dimension cube."""
    return math.fsum(cube["numerator"].to_list()) / math.fsum(cube["denominator"].to_list())


# --- the survey --------------------------------------------------------------------------------


def stdlib_weighted() -> dict[str, tuple[float, float, float]]:
    """Weight sum, weighted died and weighted born by age group, from the raw women's file."""
    groups: dict[str, list[list[float]]] = {}
    with WOMEN.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            w = int(row[WEIGHT]) / 1e6
            died = float(row["Sons who have died"]) + float(row["Daughters who have died"])
            born = float(row["Total children ever born"])
            groups.setdefault(row[AGE], []).append([w, w * died, w * born])
    out: dict[str, tuple[float, float, float]] = {}
    for age, rows in groups.items():
        w, died, born = (math.fsum(column) for column in zip(*rows, strict=True))
        out[age] = (w, died, born)
    return out


@needs_data
def test_the_weighted_survey_cube_matches_a_stdlib_computation() -> None:
    expected = stdlib_weighted()
    cube = cd_ceb_cube(WOMEN, HOUSEHOLDS, dimensions=[AGE], weighted=True)
    assert cube[AGE].to_list() == sorted(expected)
    for age, weight_sum, died, born, ratio in cube.select(
        AGE, "weight_sum", "numerator", "denominator", "ratio"
    ).rows():
        for got, want in zip((weight_sum, died, born), expected[age], strict=True):
            assert math.isclose(got, want, rel_tol=RATIO_REL_TOL)
        assert math.isclose(ratio, died / born, rel_tol=RATIO_REL_TOL)
    overall = math.fsum(v[1] for v in expected.values()) / math.fsum(
        v[2] for v in expected.values()
    )
    assert round(overall, 6) == 0.199651
    assert round(total_ratio(cube), 6) == 0.199651


@needs_data
def test_cli_weighted(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["cd-ceb", "--women", str(WOMEN), "--households", str(HOUSEHOLDS), "-d", AGE]
    assert main([*argv, "--weighted"]) == 0
    out = pl.read_csv(io.StringIO(capsys.readouterr().out))
    assert out.columns == ["cut_size", "cut", AGE, *SCHEMA[3:]]
    assert round(total_ratio(out), 6) == 0.199651
    assert main(argv) == 0
    out = pl.read_csv(io.StringIO(capsys.readouterr().out))
    assert out.columns == ["cut_size", "cut", AGE, "rows", "numerator", "denominator", "ratio"]
    assert (out["numerator"].sum(), out["denominator"].sum()) == (4778, 23666)


# --- the library -------------------------------------------------------------------------------


def test_weighted_sums_and_unweighted_rows() -> None:
    cube = weighted(frame([1, 3], num=[1, 2]))
    assert cube.columns == SCHEMA
    assert cube.schema["weight_sum"] == cube.schema["numerator"] == pl.Float64
    assert cube.schema["denominator"] == pl.Float64
    assert sums(cube) == [(2, 4.0, 7.0, 40.0)]
    assert ratio_matches(cube["ratio"].item(), 7 / 40)
    assert weighted(frame([100, 100]), min_rows=3).height == 0  # rows, not weight


@pytest.mark.parametrize("min_rows", [1, 2, 7, 30])
def test_every_cut_matches_the_oracle(min_rows: int) -> None:
    """Integer weights, so both sides add exactly: weighted sums are sums of weight * measure."""
    rng = random.Random(17)
    records: list[dict[str, Any]] = [
        {
            **{d: rng.choice(["x", "y", "z", None]) for d in "abc"},
            "num": rng.randrange(5),
            "den": rng.randrange(1, 9),
            "w": rng.randrange(4),
        }
        for _ in range(200)
    ]
    scaled = [{**r, "num": r["w"] * r["num"], "den": r["w"] * r["den"]} for r in records]
    cube = ratio_cube(
        pl.DataFrame(records), list("abc"), "num", "den", weight="w", min_rows=min_rows
    )
    expected = naive_cube(scaled, list("abc"), "num", "den", min_rows=min_rows)
    assert_matches_oracle(cube.drop("weight_sum").rows(), expected)
    for row in cube.iter_rows(named=True):
        cell = [r for r in records if all(r[d] == row[d] for d in row["cut"].split("|"))]
        assert row["weight_sum"] == sum(r["w"] for r in cell)


def test_a_dimension_may_be_called_weight_sum_only_without_weights() -> None:
    data = pl.DataFrame({"weight_sum": ["p", "q"], "g": ["a", "a"], "num": [1, 2], "w": [1, 1]})
    for min_rows in (1, 2):
        cube = ratio_cube(data, ["g", "weight_sum"], "num", "num", min_rows=min_rows)
        assert cube.filter(cut="g")["rows"].to_list() == [2]
    with pytest.raises(ValueError, match="clash with output columns"):
        ratio_cube(data, ["weight_sum"], "num", "num", weight="w")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((["w"], "num", "den"), "'w' cannot be both the weight and a dimension"),
        ((["g"], "w", "den"), "'w' cannot be both the weight and a measure"),
        ((["g"], "num", "w"), "'w' cannot be both the weight and a measure"),
    ],
)
def test_the_weight_is_no_dimension_and_no_measure(
    arguments: tuple[list[str], str, str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ratio_cube(frame([1]), *arguments, weight="w")


def test_the_weight_must_be_a_numeric_column() -> None:
    with pytest.raises(ValueError, match=r"columns not found in data: \['w'\]"):
        weighted(frame([1]).drop("w"))
    with pytest.raises(ValueError, match="column 'w' must be numeric"):
        weighted(frame(["1"]))


@pytest.mark.parametrize("policy", ["error", "zero"])
def test_a_null_weight_is_never_zero(policy: NullMeasures) -> None:
    with pytest.raises(ValueError, match=r"column 'w' is null in 1 row.*'drop'") as error:
        weighted(frame([1, None]), null_measures=policy)
    assert "or 'zero'" not in str(error.value)


def test_drop_leaves_a_null_weight_out(caplog: pytest.LogCaptureFixture) -> None:
    assert sums(weighted(frame([2, None]), null_measures="drop")) == [(1, 2.0, 2.0, 20.0)]
    assert caplog.messages == ["null_measures='drop': 1 rows have a null measure or weight"]


def test_zero_still_counts_a_null_measure_as_zero() -> None:
    cube = weighted(frame([2, 3], num=[None, 1]), null_measures="zero")
    assert sums(cube) == [(2, 5.0, 3.0, 50.0)]


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        (math.nan, "column 'w' is NaN or infinite"),
        (math.inf, "column 'w' is NaN or infinite"),
        (-1.0, "column 'w' is negative"),
    ],
)
def test_an_invalid_weight_follows_on_invalid(value: float, problem: str) -> None:
    data = frame([2.0, value])
    with pytest.raises(ValueError, match=f"{problem} in 1 row .first at row 2."):
        weighted(data)
    assert sums(weighted(data, on_invalid="drop")) == [(1, 2.0, 2.0, 20.0)]
    ((rows, weight_sum, *_),) = sums(weighted(data, on_invalid="warn"))
    assert rows == 2
    assert repr(weight_sum) == repr(2.0 + value)  # kept as read; repr, so that NaN compares


@pytest.mark.parametrize("on_invalid", ["error", "drop", "warn"])
def test_a_weight_of_zero_is_allowed(on_invalid: OnInvalid) -> None:
    cube = weighted(frame([0, 0]), on_invalid=on_invalid)
    assert sums(cube) == [(2, 0.0, 0.0, 0.0)]
    assert cube["ratio"].to_list() == [None]


def test_weighted_sums_have_no_integer_limit() -> None:
    data = frame([1, 1], num=[2**62, 2**62])
    with pytest.raises(ValueError, match="too large to sum exactly"):
        ratio_cube(data, ["g"], "num", "den")
    assert weighted(data)["numerator"].to_list() == [2.0**63]


def test_empty_weighted_cube_has_the_schema() -> None:
    cube = weighted(frame([1]), min_rows=2)
    assert cube.is_empty()
    assert cube.schema == weighted(frame([1])).schema
    assert not list(iter_ratio_cube(frame([1]), ["g"], "num", "den", weight="w", min_rows=2))


# --- the command line --------------------------------------------------------------------------


def test_cli_weight_column(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    header = ("g", "num", "den", "w")
    path = write_text(
        tmp_path / "w.csv",
        csv_text(header, [("a", "1", "10", "0.5"), ("a", "2", "10", "1.5"), ("a", "9", "9", "-")]),
    )
    argv = ["ratio-cube", str(path), "-d", "g", "--numerator", "num", "--denominator", "den"]
    flags = ["--weight", "w", "--null-value", "-", "--null-measures", "drop"]
    assert main([*argv, *flags]) == 0
    header_line, line = capsys.readouterr().out.splitlines()
    assert header_line == ",".join(SCHEMA)
    *cells, ratio = line.split(",")
    assert cells == ["1", "g", "a", "2", "2.0", "3.5", "20.0"]
    assert ratio_matches(float(ratio), 0.175)
    assert main([*argv, "--weight", "w"]) == 2
    assert "column 'w' has '-', which is not a number" in capsys.readouterr().err


def test_cli_weighted_numbers_may_pass_int64(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """As in the library: the sums are floats, so a large whole number is no error."""
    big = str(2**64)
    path = write_text(
        tmp_path / "w.csv", csv_text(("g", "num", "den", "w"), [("a", big, "1", "1")])
    )
    argv = ["ratio-cube", str(path), "-d", "g"]
    assert main([*argv, "--numerator", "num", "--denominator", "den", "--weight", "w"]) == 0
    assert float(capsys.readouterr().out.splitlines()[1].split(",")[5]) == 2.0**64
    assert main([*argv, "--numerator", "w", "--denominator", "den", "--weight", "num"]) == 0
    assert float(capsys.readouterr().out.splitlines()[1].split(",")[4]) == 2.0**64
    assert main([*argv, "--numerator", "num", "--denominator", "den"]) == 2
    assert "outside the Int64 range" in capsys.readouterr().err


# --- the survey files' weight ------------------------------------------------------------------


def survey_files(tmp_path: Path, *women: tuple[str, str, str, str]) -> tuple[Path, Path]:
    """One household; each woman is born, sons died, daughters died and the raw weight."""
    header = (*WOMEN_HEADER, WEIGHT)
    rows = [("1", "1", "20-24", *woman) for woman in women]
    return (
        write_indexed_csv(tmp_path / "w.csv", header, rows),
        write_indexed_csv(tmp_path / "h.csv", HOUSEHOLD_HEADER, [("1", "1", "Urban", "40")]),
    )


def survey_cube(paths: tuple[Path, Path], **options: Any) -> pl.DataFrame:
    return cd_ceb_cube(*paths, dimensions=[AGE], weighted=True, **options)


def test_the_survey_weight_is_scaled(tmp_path: Path) -> None:
    paths = survey_files(tmp_path, ("4", "1", "0", "500000"), ("2", "0", "0", "2000000"))
    assert sums(survey_cube(paths)) == [(2, 2.5, 0.5, 6.0)]


@pytest.mark.parametrize(
    ("raw", "problem"),
    [("NA", "is null"), ("NaN", "is NaN or infinite"), ("-5", "is negative")],
)
def test_survey_weight_checks(tmp_path: Path, raw: str, problem: str) -> None:
    paths = survey_files(tmp_path, ("4", "1", "0", "1000000"), ("2", "0", "0", raw))
    with pytest.raises(ValueError, match=f"{problem} in 1 row .first at row 2.") as error:
        survey_cube(paths)
    assert "Women's individual sample weight" in str(error.value)
    options: dict[str, Any] = {"null_measures": "drop", "on_invalid": "drop"}
    assert sums(survey_cube(paths, **options)) == [(1, 1.0, 1.0, 4.0)]
    # without weights the column is not looked at
    assert cd_ceb_cube(*paths, dimensions=[AGE])["rows"].to_list() == [2]


def test_zero_raises_for_a_null_survey_weight(tmp_path: Path) -> None:
    paths = survey_files(tmp_path, ("4", "1", "0", "1000000"), ("2", "NA", "0", "NA"))
    with pytest.raises(ValueError, match=r"sample weight.* is null in 1 row.*as 0"):
        survey_cube(paths, null_measures="zero")


def test_weighted_births_have_no_integer_limit(tmp_path: Path) -> None:
    half = str(5 * 10**18)  # two of them pass Int64
    paths = survey_files(tmp_path, (half, "1", "0", "1000000"), (half, "1", "0", "1000000"))
    with pytest.raises(ValueError, match="too large to sum exactly"):
        cd_ceb_cube(*paths, dimensions=[AGE])
    assert survey_cube(paths)["denominator"].to_list() == [1e19]


def test_survey_weight_that_is_text_or_absent(tmp_path: Path) -> None:
    paths = survey_files(tmp_path, ("4", "1", "0", "one"))
    with pytest.raises(ValueError, match="has 'one', which is not a number"):
        survey_cube(paths)
    bare = write_indexed_csv(tmp_path / "b.csv", WOMEN_HEADER, [("1", "1", "20-24", "1", "0", "0")])
    with pytest.raises(ValueError, match=r"columns not found in data.*sample weight"):
        survey_cube((bare, paths[1]))


def test_the_survey_weight_cannot_be_a_dimension(tmp_path: Path) -> None:
    paths = survey_files(tmp_path, ("4", "1", "0", "1000000"))
    with pytest.raises(ValueError, match="cannot be both the weight and a dimension"):
        cd_ceb_cube(*paths, dimensions=[WEIGHT], weighted=True)
    assert cd_ceb_cube(*paths, dimensions=[WEIGHT])[WEIGHT].to_list() == ["1000000"]


def test_weights_leave_the_cells_of_a_death_count_as_they_are(tmp_path: Path) -> None:
    paths = survey_files(tmp_path, ("4", "1", "0", "1000000"), ("4", "2", "1", "1000000"))
    sons = "Sons who have died"
    for on in (False, True):
        assert cd_ceb_cube(*paths, dimensions=[sons], weighted=on)[sons].to_list() == ["1", "2"]


def test_weighted_deaths_do_not_wrap(tmp_path: Path) -> None:
    half = str(5 * 10**18)  # sons + daughters passes Int64
    paths = survey_files(tmp_path, (half, half, half, "1000000"))
    cube = survey_cube(paths, on_invalid="warn")
    assert cube["numerator"].to_list() == [1e19]
