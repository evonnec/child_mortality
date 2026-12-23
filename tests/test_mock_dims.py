"""Dimension semantics: natural ordering (#15) and configurable null tokens (#16).

#15 asks for grouping and sorting on the original dtype. Categorical is not pinned: polars 2 sorts
it lexically (there is no physical-order sort any more), which is what today's String cast gives.
"""

import logging
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from child_mortality.cli import _read_generic, main
from child_mortality.cube import ratio_cube
from child_mortality.survey import cd_ceb_cube, load_households, load_women
from conftest import DATA_DIR, HOUSEHOLD_HEADER, WOMEN_HEADER, needs_data, write_indexed_csv
from mock_helpers import csv_text, write_text


def one_dim(values: list[Any], dtype: Any) -> pl.DataFrame:
    return pl.DataFrame(
        {"g": pl.Series(values, dtype=dtype), "num": [1] * len(values), "den": [2] * len(values)}
    )


def labels(frame: pl.DataFrame) -> list[str | None]:
    return frame.filter(pl.col("cut") == "g")["g"].to_list()


# --- ordering (#15) -----------------------------------------------------------------------------


def test_integer_dimension_sorts_numerically() -> None:
    out = ratio_cube(one_dim([10, 2, 1, 11, 9, 20], pl.Int64), ["g"], "num", "den")
    assert labels(out) == ["1", "2", "9", "10", "11", "20"]


def test_negative_integers_sort_numerically() -> None:
    out = ratio_cube(one_dim([-1, -10, 2, 0], pl.Int64), ["g"], "num", "den")
    assert labels(out) == ["-10", "-1", "0", "2"]


def test_float_dimension_sorts_numerically_nulls_last() -> None:
    out = ratio_cube(one_dim([10.5, 2.25, None, 1.0], pl.Float64), ["g"], "num", "den")
    assert labels(out) == ["1.0", "2.25", "10.5", None]


def test_negative_zero_and_zero_are_one_cell() -> None:
    out = ratio_cube(one_dim([-0.0, 0.0, 1.5], pl.Float64), ["g"], "num", "den")
    assert out.filter(pl.col("cut") == "g").sort("rows")["rows"].to_list() == [1, 2]


def test_enum_dimension_keeps_declared_order() -> None:
    dtype = pl.Enum(["low", "med", "high"])
    out = ratio_cube(one_dim(["high", "low", "med", "low", None], dtype), ["g"], "num", "den")
    assert labels(out) == ["low", "med", "high", None]


def test_enum_order_inside_a_two_dimension_cut() -> None:
    dtype = pl.Enum(["low", "med", "high"])
    frame = pl.DataFrame(
        {
            "g": pl.Series(["high", "low", "high", "low"], dtype=dtype),
            "h": ["y", "y", "x", "x"],
            "num": [1, 1, 1, 1],
            "den": [2, 2, 2, 2],
        }
    )
    out = ratio_cube(frame, ["g", "h"], "num", "den").filter(pl.col("cut") == "g|h")
    assert out.select("g", "h").rows() == [("low", "x"), ("low", "y"), ("high", "x"), ("high", "y")]


@needs_data
def test_survey_household_size_is_in_numeric_order() -> None:
    out = cd_ceb_cube(
        DATA_DIR / "women.csv",
        DATA_DIR / "household.csv",
        dimensions=["Number of household members"],
    )
    sizes = [int(v) for v in out["Number of household members"].drop_nulls()]
    assert sizes == list(range(1, 25))


def test_string_dimension_order_is_lexicographic_with_nulls_last() -> None:
    """The documented contract today; stays true for String dimensions after #15."""
    out = ratio_cube(one_dim(["b", None, "B", "a", ""], pl.String), ["g"], "num", "den")
    assert labels(out) == ["", "B", "a", "b", None]


def test_output_order_does_not_depend_on_input_row_order() -> None:
    rng = random.Random(3)
    values = [rng.choice(["x", "y", "z", None]) for _ in range(200)]
    frame = pl.DataFrame({"g": values, "h": values[::-1], "num": [1] * 200, "den": [3] * 200})
    reference = ratio_cube(frame, ["g", "h"], "num", "den")
    for seed in range(3):
        shuffled = frame.sample(fraction=1.0, shuffle=True, seed=seed)
        assert ratio_cube(shuffled, ["g", "h"], "num", "den").equals(reference)


# --- null tokens (#16) --------------------------------------------------------------------------

AGE = "Age in 5-year groups"
SONS = "Sons who have died"
REGION_CSV = "region,orders,refunds\nNA,10,1\nNA,10,1\nEU,10,5\n,10,9\n"


def region_argv(path: Path, *extra: str) -> list[str]:
    return [
        "ratio-cube",
        str(path),
        "-d",
        "region",
        "--numerator",
        "refunds",
        "--denominator",
        "orders",
        *extra,
    ]


def region_cells(out: str) -> dict[str, tuple[int, float]]:
    cells: dict[str, tuple[int, float]] = {}
    for line in out.splitlines()[1:]:
        _, _, region, rows, num, _, _ = line.split(",")
        cells[region] = (int(rows), float(num))
    return cells


def test_default_tokens_merge_na_and_empty_into_one_missing_cell(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_text(tmp_path / "na.csv", REGION_CSV)
    assert main(region_argv(path)) == 0
    assert region_cells(capsys.readouterr().out) == {"EU": (1, 5.0), "": (3, 11.0)}


def test_cli_null_value_empty_only_keeps_na_as_a_category(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_text(tmp_path / "na.csv", REGION_CSV)
    assert main(region_argv(path, "--null-value", "")) == 0
    assert region_cells(capsys.readouterr().out) == {
        "EU": (1, 5.0),
        "NA": (2, 2.0),
        "": (1, 9.0),
    }


def test_cli_null_value_is_repeatable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write_text(tmp_path / "na.csv", REGION_CSV)
    assert main(region_argv(path, "--null-value", "NA", "--null-value", "")) == 0
    assert region_cells(capsys.readouterr().out) == {"EU": (1, 5.0), "": (3, 11.0)}


def test_cli_custom_null_token(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = csv_text(("region", "orders", "refunds"), [("-", "10", "1"), ("NA", "10", "1")])
    path = write_text(tmp_path / "dash.csv", text)
    assert main(region_argv(path, "--null-value", "-")) == 0
    assert region_cells(capsys.readouterr().out) == {"NA": (1, 1.0), "": (1, 1.0)}


def test_cli_token_of_dashes_and_the_two_empty_cells(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = csv_text(("region", "orders", "refunds"), [("--", "10", "1"), ("", "10", "2")])
    path = write_text(tmp_path / "dashes.csv", text)
    assert main(region_argv(path, "--null-value=--")) == 0
    cells = capsys.readouterr().out.splitlines()[1:]
    assert cells == ['1,region,"",1,2,10,0.2', "1,region,,1,1,10,0.1"]


def test_read_generic_null_values_argument(tmp_path: Path) -> None:
    path = write_text(tmp_path / "na.csv", REGION_CSV)
    frame = _read_generic(path, "refunds", "orders", null_values=[""]).collect()
    assert frame["region"].to_list() == ["NA", "NA", "EU", None]


def test_loader_null_values_argument(tmp_path: Path) -> None:
    path = write_indexed_csv(
        tmp_path / "h.csv", HOUSEHOLD_HEADER, [("1", "1", "NA", "40"), ("1", "2", "", "50")]
    )
    frame = load_households(path, null_values=[""]).collect()
    assert frame.sort("Household number")["Type of place of residence"].to_list() == ["NA", None]


def test_default_loader_reads_na_and_empty_as_null(tmp_path: Path) -> None:
    path = write_indexed_csv(
        tmp_path / "h.csv", HOUSEHOLD_HEADER, [("1", "1", "NA", "40"), ("1", "2", "", "50")]
    )
    frame = load_households(path).collect()
    assert frame["Type of place of residence"].to_list() == [None, None]


@pytest.mark.parametrize("empty", ["", '""'], ids=["unquoted", "quoted"])
def test_an_empty_field_is_a_value_unless_it_is_a_token(tmp_path: Path, empty: str) -> None:
    path = write_text(tmp_path / "e.csv", f"region,orders,refunds\n{empty},10,1\nNA,10,2\n")
    kept = _read_generic(path, "refunds", "orders", null_values=["NA"]).collect()
    assert kept["region"].to_list() == ["", None]
    nothing = _read_generic(path, "refunds", "orders", null_values=[]).collect()
    assert nothing["region"].to_list() == ["", "NA"]
    missing = _read_generic(path, "refunds", "orders", null_values=[""]).collect()
    assert missing["region"].to_list() == [None, "NA"]


def test_a_quoted_token_is_null_too(tmp_path: Path) -> None:
    path = write_text(tmp_path / "q.csv", 'region,orders,refunds\n"-",10,1\n')
    frame = _read_generic(path, "refunds", "orders", null_values=["-"]).collect()
    assert frame["region"].to_list() == [None]


@pytest.mark.parametrize("token", ['"', '""', 'say "NA"', "a,b", "a\nb", " NA", "é"])
def test_a_token_is_compared_with_the_value_and_not_with_its_quoting(
    tmp_path: Path, token: str
) -> None:
    values = ['"', '""', '""""', 'say "NA"', 'say ""NA""', "a,b", "a\nb", " NA", "NA", "é"]
    rows = [(value, "10", "1") for value in values]
    path = write_text(tmp_path / "s.csv", csv_text(("^region$", "orders", "refunds"), rows))
    frame = _read_generic(path, "refunds", "orders", null_values=[token]).collect()
    assert frame["^region$"].to_list() == [None if v == token else v for v in values]


@pytest.mark.parametrize(
    ("value", "tokens", "found"),
    [("NA", [""], "has 'NA'"), ("", ["NA"], "has an empty field"), ("-", ["NA"], "has '-'")],
)
def test_a_measure_that_is_no_longer_null_is_a_conversion_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    value: str,
    tokens: list[str],
    found: str,
) -> None:
    rows = [("a", "10", "1"), ("b", "10", value), ("c", "10", "later")]
    path = write_text(tmp_path / "m.csv", csv_text(("region", "orders", "refunds"), rows))
    with pytest.raises(ValueError, match=f"'refunds' {found}.*first at row 2"):
        _read_generic(path, "refunds", "orders", null_values=tokens)
    flags = [argument for token in tokens for argument in ("--null-value", token)]
    assert main(region_argv(path, *flags)) == 2
    (line,) = capsys.readouterr().err.splitlines()
    assert f"column 'refunds' {found}, which is not a number (first at row 2)" in line
    # the flag replaces the default: alone, this token would turn NA and empty into categories
    assert line.endswith("(CLI: --null-value), together with the file's other null tokens")


def survey_pair(tmp_path: Path, women: Sequence[Sequence[str]]) -> tuple[Path, Path]:
    header = (*WOMEN_HEADER, "caseid")
    houses = [("1", "1", "NA", "40"), ("", "2", "Rural", "50")]
    return (
        write_indexed_csv(tmp_path / "w.csv", header, women),
        write_indexed_csv(tmp_path / "h.csv", HOUSEHOLD_HEADER, houses),
    )


def test_a_literal_na_in_a_count_is_an_error_when_na_is_not_a_token(tmp_path: Path) -> None:
    women, houses = survey_pair(tmp_path, [("1", "1", "20-24", "2", "NA", "0", "a")])
    with pytest.raises(ValueError, match=f"'{SONS}' has 'NA', which is not a number"):
        cd_ceb_cube(women, houses, dimensions=[AGE], null_values=[""])


def test_cd_ceb_reads_both_files_with_the_same_tokens(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    women, houses = survey_pair(tmp_path, [("1", "1", "NA", "2", "1", "0", "a")])
    place = "Type of place of residence"
    cells = pl.col("cut") == f"{AGE}|{place}"
    cube = cd_ceb_cube(women, houses, dimensions=[AGE, place], null_values=[""])
    assert cube.filter(cells).select(AGE, place).rows() == [("NA", "NA")]
    # a generator is read once, and still serves both files
    cube = cd_ceb_cube(women, houses, dimensions=[AGE, place], null_values=iter(["NA"]))  # type: ignore[arg-type]
    assert cube.filter(cells).select(AGE, place).rows() == [(None, None)]
    argv = ["cd-ceb", "--women", str(women), "--households", str(houses), "-d", place, "--report"]
    assert main([*argv, "--null-value", ""]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[1] == f"1,{place},NA,1,1,2,0.5"
    assert f"nulls in dimension '{place}': 0" in err


def test_identifiers_are_missing_when_empty_or_na_whatever_the_tokens(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Empty keys must not match each other, nor empty ids count as repeats."""
    rows = [("", "2", "20-24", "2", "0", "0", ""), ("NA", "2", "20-24", "3", "0", "0", "")]
    women, houses = survey_pair(tmp_path, rows)
    place = "Type of place of residence"
    with caplog.at_level(logging.INFO, "child_mortality"):
        cube = cd_ceb_cube(women, houses, dimensions=[place], null_values=["-"])
    assert cube.select(place, "rows").rows() == [(None, 2)]
    assert "unmatched women: 2" in caplog.messages
    assert "duplicate women ids: 0" in caplog.messages


def test_a_token_of_digits_is_still_a_number_in_an_identifier(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """99 can mean a missing answer; cluster 99 and household 99 are real all the same."""
    ids = ("Cluster number", "Household number")
    women = write_indexed_csv(
        tmp_path / "w.csv",
        (*WOMEN_HEADER, "caseid"),
        [("99", "1", "99", "2", "1", "0", "99"), ("1", "99", "20-24", "3", "0", "0", "-9")],
    )
    houses = write_indexed_csv(
        tmp_path / "h.csv",
        HOUSEHOLD_HEADER,
        [("99", "1", "Urban", "40"), ("1", "99", "99", "50"), ("-9", "99", "Rural", "50")],
    )
    tokens = ["99", "-9"]
    place = "Type of place of residence"
    with caplog.at_level(logging.INFO, "child_mortality"):
        cube = cd_ceb_cube(women, houses, dimensions=[AGE, place], null_values=tokens)
    cells = cube.filter(cut=f"{AGE}|{place}").select(AGE, place, "rows").rows()
    assert cells == [("20-24", None, 1), (None, "Urban", 1)]
    assert "unmatched women: 0" in caplog.messages
    assert load_women(women, null_values=tokens).collect()["caseid"].to_list() == ["99", None]
    keys = load_households(houses, null_values=tokens).select(ids).collect().rows()
    assert keys == [("99", "1"), ("1", "99"), (None, "99")]


@pytest.mark.parametrize("bad", ["NA", ["NA", 1], None, {"region": "NA"}])
def test_null_values_must_be_a_sequence_of_strings(tmp_path: Path, bad: Any) -> None:
    path = write_text(tmp_path / "na.csv", REGION_CSV)
    with pytest.raises(ValueError, match="null_values must be a sequence of strings"):
        _read_generic(path, "refunds", "orders", null_values=bad)


def test_a_null_token_that_is_not_unicode_is_one_line_and_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_text(tmp_path / "na.csv", REGION_CSV)
    assert main(region_argv(path, "--null-value", "\udce9")) == 2  # a Latin-1 e with an accent
    (line,) = capsys.readouterr().err.splitlines()
    assert line == "child-mortality: error: null value '\\udce9' is not valid UTF-8"
