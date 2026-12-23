"""Invalid values, unmatched women and the data-quality report."""

import logging
from decimal import Decimal
from itertools import product
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from child_mortality.cli import main
from child_mortality.cube import NullMeasures, OnInvalid, ratio_cube
from child_mortality.survey import cd_ceb_cube
from conftest import DATA_DIR, HOUSEHOLD_HEADER, WOMEN_HEADER, write_csv, write_indexed_csv

AGE = "Age in 5-year groups"
NAN, INF = float("nan"), float("inf")
BORN, SONS, DAUGHTERS = WOMEN_HEADER[3:]
TAIL = (
    "; clean the values at the source, or set on_invalid (CLI: --on-invalid) to 'drop' to leave"
    " those rows out or 'warn' to keep them as they are"
)


def survey_files(tmp_path: Path, *counts: tuple[str, str, str]) -> tuple[Path, Path]:
    """One woman per (born, sons died, daughters died), all in the one household."""
    women = [("1", "1", "30-34", *row) for row in counts]
    return (
        write_indexed_csv(tmp_path / "w.csv", WOMEN_HEADER, women),
        write_indexed_csv(tmp_path / "h.csv", HOUSEHOLD_HEADER, [("1", "1", "Urban", "40")]),
    )


def sums(cube: pl.DataFrame) -> tuple[Any, ...]:
    return cube.select("rows", "numerator", "denominator").row(0)


def messages(caplog: pytest.LogCaptureFixture, level: int = logging.WARNING) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == level]


def test_the_error_names_every_column_its_count_and_first_row() -> None:
    frame = pl.DataFrame({"g": ["x"] * 4, "n": [1.0, NAN, INF, 1.0], "d": [1.0, 1.0, 1.0, -INF]})
    with pytest.raises(ValueError) as error:
        ratio_cube(frame, ["g"], "n", "d")
    assert str(error.value) == (
        "column 'n' is NaN or infinite in 2 rows (first at row 2); "
        "column 'd' is NaN or infinite in 1 row (first at row 4)"
        f"{TAIL} (a NaN makes the ratio of its cells NaN)"
    )


def test_drop_leaves_the_whole_row_out(caplog: pytest.LogCaptureFixture) -> None:
    frame = pl.DataFrame({"g": ["x"] * 3, "n": [1.0, NAN, 2.0], "d": [2.0, 5.0, INF]})
    assert sums(ratio_cube(frame, ["g"], "n", "d", on_invalid="drop")) == (1, 1.0, 2.0)
    assert messages(caplog) == [
        "on_invalid='drop': leaving out 2 rows with an invalid value; "
        "column 'n' is NaN or infinite in 1 row (first at row 2); "
        "column 'd' is NaN or infinite in 1 row (first at row 3)"
    ]


def test_warn_keeps_the_values(caplog: pytest.LogCaptureFixture) -> None:
    frame = pl.DataFrame({"g": ["x", "x", "y"], "n": [1.0, NAN, 1.0], "d": [2.0, 2.0, 4.0]})
    cube = ratio_cube(frame, ["g"], "n", "d", on_invalid="warn")
    assert str(cube["ratio"].to_list()) == "[nan, 0.25]"
    assert cube["rows"].to_list() == [2, 1]
    assert messages(caplog) == [
        "on_invalid='warn': keeping 1 row with an invalid value; "
        "column 'n' is NaN or infinite in 1 row (first at row 2)"
    ]


def test_an_unknown_policy_is_rejected() -> None:
    frame = pl.DataFrame({"g": ["x"], "n": [1], "d": [2]})
    with pytest.raises(ValueError, match="on_invalid must be one of"):
        ratio_cube(frame, ["g"], "n", "d", on_invalid="skip")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "dtype", [pl.Int8, pl.UInt64, pl.Int128, pl.Float32, pl.Decimal(10, 2)], ids=str
)
def test_every_numeric_dtype_passes_the_finite_check(dtype: pl.DataType) -> None:
    values: list[Any] = [Decimal(1), None] if isinstance(dtype, pl.Decimal) else [1, None]
    frame = pl.DataFrame({"g": ["x", "x"], "n": values}, schema_overrides={"n": dtype})
    cube = ratio_cube(frame, ["g"], "n", "n", null_measures="drop")
    assert sums(cube) == (1, 1.0, 1.0)


def test_a_boolean_measure_is_still_not_numeric() -> None:
    frame = pl.DataFrame({"g": ["x"], "n": [True], "d": [2]})
    with pytest.raises(ValueError, match="must be numeric, not Boolean"):
        ratio_cube(frame, ["g"], "n", "d")


@pytest.mark.parametrize("token", ["NaN", "inf", "-inf", "1e999"])
def test_cli_rejects_text_that_casts_to_a_non_finite_number(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], token: str
) -> None:
    path = write_csv(tmp_path / "f.csv", ("g", "n", "d"), [("x", "1", "2"), ("x", "1", token)])
    argv = ["ratio-cube", str(path), "-d", "g", "--numerator", "n", "--denominator", "d"]
    assert main(argv) == 2
    (line,) = capsys.readouterr().err.splitlines()
    assert line.startswith("child-mortality: error: column 'd' is NaN or infinite in 1 row")
    assert "(first at row 2); clean the values" in line
    assert "--on-invalid" in line


# (num, den) with a null, an invalid value, both at once, and neither
MIXED = [(1.0, 4.0), (None, 4.0), (NAN, 4.0), (None, INF)]


@pytest.mark.parametrize(
    ("null_measures", "on_invalid", "expected", "dropped", "warned"),
    [
        ("drop", "drop", (1, 1.0, 4.0), 3, None),
        ("drop", "warn", (2, NAN, 8.0), 2, "keeping 1 row with"),
        ("zero", "drop", (2, 1.0, 8.0), 2, "leaving out 2 rows"),
        ("zero", "warn", (4, NAN, INF), 0, "keeping 2 rows with"),
    ],
)
def test_nulls_and_invalid_values_together(
    caplog: pytest.LogCaptureFixture,
    null_measures: NullMeasures,
    on_invalid: OnInvalid,
    expected: tuple[int, float, float],
    dropped: int,
    warned: str | None,
) -> None:
    """A row that is null and invalid is counted as both and dropped once."""
    num, den = zip(*MIXED, strict=True)
    frame = pl.DataFrame({"g": ["x"] * 4, "n": num, "d": den})
    with caplog.at_level(logging.INFO, "child_mortality"):
        cube = ratio_cube(
            frame, ["g"], "n", "d", null_measures=null_measures, on_invalid=on_invalid
        )
    assert str(sums(cube)) == str(expected)
    info = messages(caplog, logging.INFO)
    assert info[-2:] == ["invalid rows: 2", f"dropped rows: {dropped}"]
    said = [m for m in messages(caplog) if m.startswith("on_invalid")]
    if warned is None:
        assert said[0].startswith("on_invalid='drop': leaving out 2 rows")
    else:
        assert warned in said[0]


def test_warn_says_nothing_when_every_invalid_row_is_dropped_as_null(
    caplog: pytest.LogCaptureFixture,
) -> None:
    frame = pl.DataFrame({"g": ["x", "x"], "n": [1.0, None], "d": [2.0, NAN]})
    cube = ratio_cube(frame, ["g"], "n", "d", null_measures="drop", on_invalid="warn")
    assert sums(cube) == (1, 1.0, 2.0)
    assert messages(caplog) == ["null_measures='drop': 1 rows have a null measure"]


@pytest.mark.parametrize(
    ("counts", "problem"),
    [
        (("-1", "0", "0"), f"column {BORN!r} is negative"),
        (("2", "-1", "0"), f"column {SONS!r} is negative"),
        (("2", "0", "-1"), f"column {DAUGHTERS!r} is negative"),
        (("1", "1", "1"), f"{SONS!r} + {DAUGHTERS!r} is more than {BORN!r}"),
        # one count unknown, the known one already too high
        (("1", "2", "NA"), f"{SONS!r} + {DAUGHTERS!r} is more than {BORN!r}"),
    ],
)
def test_each_count_rule(tmp_path: Path, counts: tuple[str, str, str], problem: str) -> None:
    women, households = survey_files(tmp_path, ("3", "1", "1"), counts)
    null_policies: tuple[NullMeasures, ...] = ("drop", "zero")
    for null_measures in null_policies:
        with pytest.raises(ValueError) as error:
            cd_ceb_cube(women, households, dimensions=[AGE], null_measures=null_measures)
        assert str(error.value) == f"{problem} in 1 row (first at row 2){TAIL}"


@pytest.mark.parametrize(
    "counts",
    [("0", "0", "0"), ("2", "1", "1"), ("NA", "2", "1"), ("1", "1", "NA"), ("NA", "NA", "NA")],
)
def test_counts_that_break_no_rule(tmp_path: Path, counts: tuple[str, str, str]) -> None:
    """An unknown count never makes a row invalid, also when ``zero`` then reads it as 0."""
    women, households = survey_files(tmp_path, counts)
    cube = cd_ceb_cube(women, households, dimensions=[AGE], null_measures="zero")
    assert cube["rows"].to_list() == [1]


@pytest.mark.parametrize(
    ("null_measures", "on_invalid"), list(product(("drop", "zero"), ("drop", "warn")))
)
def test_cd_ceb_policies_together(
    tmp_path: Path, null_measures: NullMeasures, on_invalid: OnInvalid
) -> None:
    women, households = survey_files(tmp_path, ("3", "1", "0"), ("1", "2", "NA"))
    cube = cd_ceb_cube(
        women,
        households,
        dimensions=[AGE],
        null_measures=null_measures,
        on_invalid=on_invalid,
    )
    kept = null_measures == "zero" and on_invalid == "warn"
    assert sums(cube) == ((2, 3.0, 4.0) if kept else (1, 1.0, 3.0))


def unmatched_files(tmp_path: Path) -> tuple[Path, Path]:
    women = [("1", "1", "30-34", "2", "0", "1")]
    women += [(key, "7", "30-34", "1", "0", "0") for key in ("7", "NA")]
    return (
        write_indexed_csv(tmp_path / "w.csv", WOMEN_HEADER, women),
        write_indexed_csv(tmp_path / "h.csv", HOUSEHOLD_HEADER, [("1", "1", "Urban", "40")]),
    )


def test_unmatched_women_are_counted(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    women, households = unmatched_files(tmp_path)
    assert cd_ceb_cube(women, households, dimensions=[AGE])["rows"].to_list() == [3]
    said = "2 women have no matching household (first at row 2)"
    assert messages(caplog) == [f"{said}; kept with missing household values"]
    with pytest.raises(ValueError) as error:
        cd_ceb_cube(women, households, dimensions=[AGE], require_match=True)
    assert str(error.value).startswith(f"{said}; check 'Cluster number' and 'Household number'")
    assert "--require-match" in str(error.value)


def test_require_match_passes_when_every_woman_matches(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    women, households = survey_files(tmp_path, ("1", "0", "0"))
    assert cd_ceb_cube(women, households, dimensions=[AGE], require_match=True).height == 1
    assert messages(caplog) == []


def test_report_counts_repeated_women_and_nulls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    header = ("caseid", *WOMEN_HEADER)
    rows = [("a", "1", "1", "NA", "2", "0", "1")] * 3
    rows += [("NA", "1", "1", "30-34", "1", "1", "1")] * 2  # a missing id is not a repeat
    women = write_csv(tmp_path / "w.csv", header, rows)
    households = write_csv(tmp_path / "h.csv", HOUSEHOLD_HEADER, [("1", "1", "Urban", "40")])
    argv = ["cd-ceb", "--women", str(women), "--households", str(households), "-d", AGE]
    assert main([*argv, "--on-invalid", "drop", "--report"]) == 0
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].startswith("child-mortality: warning: on_invalid='drop': leaving out 2 rows")
    assert lines[1:] == [
        f"child-mortality: report: {line}"
        for line in (
            "women rows: 5",
            "household rows: 1",
            "joined rows: 3",
            "unmatched women: 0",
            "duplicate women ids: 2",
            f"nulls in dimension {AGE!r}: 3",
            "invalid rows: 2",
            "dropped rows: 2",
        )
    ]
    # without the flag, and after a run with it, only the warning is printed
    assert main([*argv, "--on-invalid", "drop"]) == 0
    assert len(capsys.readouterr().err.splitlines()) == 1


def test_report_on_the_shipped_data(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, "child_mortality"):
        cd_ceb_cube(DATA_DIR / "women.csv", DATA_DIR / "household.csv", max_dims=1)
    info = messages(caplog, logging.INFO)
    assert info[:5] == [
        "women rows: 8,348",
        "household rows: 6,290",
        "joined rows: 8,348",
        "unmatched women: 0",
        "duplicate women ids: 0",
    ]
    assert "nulls in dimension 'Time to get to water source (minutes)': 161" in info
    assert info[-2:] == ["invalid rows: 0", "dropped rows: 0"]


def test_report_says_when_women_have_no_id(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    women, households = survey_files(tmp_path, ("1", "0", "0"))
    with caplog.at_level(logging.INFO, "child_mortality"):
        cd_ceb_cube(women, households, dimensions=[AGE])
    said = "duplicate women ids: not checked (no 'caseid' column)"
    assert said in messages(caplog, logging.INFO)


def test_ratio_cube_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write_csv(tmp_path / "f.csv", ("g", "n", "d"), [("NA", "1", "2"), ("x", "NA", "2")])
    argv = ["ratio-cube", str(path), "-d", "g", "--numerator", "n", "--denominator", "d"]
    assert main([*argv, "--null-measures", "drop", "--report"]) == 0
    assert capsys.readouterr().err.splitlines()[1:] == [
        "child-mortality: report: rows read: 2",
        "child-mortality: report: nulls in dimension 'g': 1",
        "child-mortality: report: invalid rows: 0",
        "child-mortality: report: dropped rows: 1",
    ]
