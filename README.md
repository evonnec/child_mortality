# child-mortality

Ratio metrics over every dimensional cut of a table, with pruning for the thresholded case.
Includes a CLI and a survey application: under-5 mortality (CD/CEB) from household survey data.

## What it is

Input: a table with several categorical dimension columns and two numeric measure columns. For
any group of rows the metric is

    ratio = sum(numerator) / sum(denominator)

A *cut* is a subset of the dimensions; a *cell* is one combination of values within a cut. Two
problems are solved:

1. **Full cube.** For the first `k` dimensions, compute the ratio for every cell of every cut of
   size 1..`k` (every non-empty subset of those `k` dimensions, every value combination that
   occurs in the data). There is no grand-total row. Pass only those `k` dimensions and leave
   `--max-dims` unset. On the survey data with k = 3 (`Age in 5-year groups`,
   `Type of place of residence`, `Number of household members`) this gives 7 cuts and 555 cells:

   ```sh
   uv run child-mortality cd-ceb --women data/women.csv --households data/household.csv \
       -d "Age in 5-year groups" -d "Type of place of residence" \
       -d "Number of household members" -o problem1.csv
   ```

   ```python
   from child_mortality import DIMENSIONS, cd_ceb_cube

   cube = cd_ceb_cube("data/women.csv", "data/household.csv", dimensions=DIMENSIONS[:3])
   # any frame: ratio_cube(df, dims[:3], numerator, denominator)
   ```

   `--max-dims` is not the same thing: it caps the cut size over *all* listed dimensions.
   `cd-ceb --max-dims 3` with the default nine dimensions is 129 cuts and 75,626 cells.
2. **Thresholded ("iceberg") cube.** With many dimensions the number of cuts and cells explodes,
   so return only cells that contain at least `min_rows` input rows, and avoid computing the rest.
   A finer cell never has more rows than a coarser cell that contains it, so whole branches can
   be skipped.

Application: where birth and death registries are incomplete, household surveys of women give a
proxy for under-5 mortality, CD/CEB = children died / children ever born, usually reported by the
mother's 5-year age group. `cd_ceb_cube` joins the women's and household files and cuts the ratio
by nine dimensions:

`Age in 5-year groups`, `Type of place of residence`, `Number of household members`,
`Source of drinking water`, `Time to get to water source (minutes)`, `Type of toilet facility`,
`Has electricity`, `Has radio`, `Age of head of household`.

    CD/CEB = sum(Sons who have died + Daughters who have died) / sum(Total children ever born)

## Install and quickstart

Requires Python 3.15 and [uv](https://docs.astral.sh/uv/). The only runtime dependency is polars
(2.0 or newer; CI tests that floor as well as the locked version).

```sh
uv sync
uv run child-mortality cd-ceb \
    --women data/women.csv --households data/household.csv --max-dims 2 -o out.csv
```

This caps cuts at two dimensions over all nine survey dimensions; it is not problem 1. For
problem 1 (every cut of the first k dimensions), pass those k dimensions with `-d` (see above).

For exploratory use, add a `--min-rows` such as 30. Most cells of a wide cube hold a handful of
rows: of the 1,546,271 cells of the nine-dimension survey cube, 99.2% have fewer than 30 women, and
`--min-rows 30` leaves 11,706:

```sh
uv run child-mortality cd-ceb \
    --women data/women.csv --households data/household.csv --min-rows 30 -o out.csv
```

Any CSV works with `ratio-cube`. `-d` is repeatable; `--numerator` and `--denominator` name the
measure columns; every other column is read as a string, and `NA` or empty values are null (see
[Null tokens](#null-tokens): a real category spelled `NA` is merged with missing unless you say
otherwise). A row
with more fields than the header (often an unquoted comma in a value) is an error, and so is a
header that repeats a name (two unnamed columns included). A measure column whose values are all
written as whole numbers (digits, with an optional sign) is summed as integers; one with a decimal
point, an exponent, `NaN` or `inf` anywhere in it, or with no value at all, is summed as floats. A
whole number that does not fit in a 64-bit integer is an error. A file name is taken as it is
written: `*`, `?` and `[...]` in it are not patterns, and a directory is an error. Column names are
taken literally too, in the CLI and the library: a column called `*` or `^a.*$` is that one column.
For example, the share of household members who are children under 5, cut by residence,
electricity and radio, keeping only cells with at least 50 households:

```sh
uv run child-mortality ratio-cube data/household.csv \
    -d "Type of place of residence" -d "Has electricity" -d "Has radio" \
    --numerator "Number of children 5 and under (de jure)" \
    --denominator "Number of de jure members" \
    --max-dims 2 --min-rows 50 -o cube.parquet
```

This gives 17 cells, from 0.228 (rural, no radio) down to 0.138 (urban with electricity). The
30 rural households with electricity (and the cells with a missing value) fall below
`--min-rows 50` and are left out.

CLI summary (`child-mortality --help` for all flags):

| Option | Meaning |
| --- | --- |
| `-d/--dimension` | Dimension column, repeatable. Required for `ratio-cube`; `cd-ceb` defaults to the nine survey dimensions. |
| `--max-dims N` | Largest cut size, over all listed dimensions (default: all of them). Not "the first N dimensions"; to cut by the first N, list only those with `-d`. |
| `--min-rows N` | Keep only cells with at least N rows (default 1). |
| `--weighted` | `cd-ceb` only: weight each woman by her sample weight. See [Weights](#weights). |
| `--weight COLUMN` | `ratio-cube` only: a column of row weights. See [Weights](#weights). |
| `--bin NAME=EDGE,...` | Replace a dimension's numbers with the intervals between ascending edges; repeatable. See [Binning](#binning). NAME ends at the last `=`. |
| `--max-cuts N` | Fail if the cube has more cuts than this (default 100,000). With `--min-rows 1` the number of cuts is known from the dimensions, so it fails before the data is read; otherwise it counts the cuts that have a cell and stops when they pass N. |
| `--max-cells N` | Fail if the cube has more cells than this (default 10,000,000). The run stops while computing and writes no output file. CSV on stdout may already hold the cells computed before the limit (see below). |
| `--null-value TOKEN` | Text the CSV writes for a missing value, for both commands; repeatable. Giving it replaces the default (`NA` and the empty field); `""` stands for the empty field. See [Null tokens](#null-tokens). |
| `--null-measures {error,drop,zero}` | What a null numerator or denominator means (default `error`): fail with a one-line message naming the column, the number of affected rows and the first one (1-based data row, header not counted); `drop` leaves such rows out entirely (complete-case); `zero` counts the null as 0 on its own side, and fails for a null [weight](#weights). For `drop` and `zero` the number of affected rows is printed to stderr. |
| `--on-invalid {error,drop,warn}` | What an invalid value means (default `error`): fail with a one-line message naming the column, the number of rows and the first one; `drop` leaves such rows out; `warn` keeps the values as they are and prints how many (a NaN makes the ratio of its cells NaN). See [Checks](#checks) for what is invalid. |
| `--require-match` | `cd-ceb` only: fail if a woman's household is not in the household file. Without it such women are kept, with missing household values, and a warning gives their number. |
| `--report` | Print a data-quality summary to stderr: rows read, nulls per dimension in the rows left, invalid rows, and rows dropped by each policy and in all; for `cd-ceb` also rows per file, rows after the join (before any is dropped), unmatched women and duplicate women ids. |
| `-v/--verbose` | Print the progress to stderr: a line every few seconds during a long run and, at the end, one for each cut size (cuts examined, cuts kept, cells) and a total with the time since the data was read, which includes writing the output done meanwhile. A cut is examined when it is rolled up and kept when it has a cell. |
| `-o/--output` | `.csv` or `.parquet` by suffix; omitted: CSV on stdout (UTF-8 with LF line endings on every platform). An existing file is replaced; the new file is written under a temporary name and moved into place, so a failed or interrupted write leaves the old file intact. |

Errors (bad arguments, missing files, invalid data) print one line, `child-mortality: error: ...`,
to stderr and exit with code 2. If the reader of stdout closes early (`... | head`), the CLI exits
quietly with code 1. `python -m child_mortality` is equivalent to the console script.

The cube is written as it is computed, a few thousand rows at a time. So a run that fails part way
(`--max-cells` with `--min-rows 1`, or running out of memory or disk) may already have written part
of the CSV to stdout: use it only if the exit code is 0. A file given with `-o` never appears in
part.

Peak memory of the whole CLI process for the nine-dimension survey cube (1,546,271 rows, 307 MB
of CSV; about 330 MB as one DataFrame), macOS, polars 2.1.0, median of nine runs to the nearest
5 MB (single runs differ by up to 10 MB, with `--min-rows 2` by 30 MB):

| `--min-rows` | stdout | `-o .csv` | `-o .parquet` |
| --- | ---: | ---: | ---: |
| 1 (default) | 200 MB | 195 MB | 265 MB |
| 2 | 240 MB | 240 MB | 275 MB |
| 30 | 145 MB | 145 MB | 150 MB |

About 110 MB of each is what the process needs to read and aggregate the data before the cube.
With `--min-rows 1` only the cuts being written are held. With a larger one the result of the
pruned walk is kept until it ends.

### Library

```python
from child_mortality import cd_ceb_cube, ratio_cube

# Survey application (polars DataFrame)
cube = cd_ceb_cube("data/women.csv", "data/household.csv", max_dims=2, min_rows=30)

# Any polars DataFrame or LazyFrame
import polars as pl

df = pl.DataFrame(
    {
        "region": ["north", "north", "south", "south"],
        "channel": ["web", "store", "web", "web"],
        "refunds": [1, 0, 2, 1],
        "orders": [10, 5, 8, 4],
    }
)
cube = ratio_cube(df, ["region", "channel"], numerator="refunds", denominator="orders")
```

`iter_ratio_cube` and `iter_cd_ceb_cube` take the same arguments and give the cube as an iterator
of DataFrames, one for each cut that has a cell, in the order of the rows of the whole cube
(concatenating them gives it; an empty cube gives none). Reading, checking and aggregating the data
happen in the call, so their errors are raised there. With `min_rows=1` each cut is then computed
when its block is asked for and none is kept, so `max_cells` can raise after some blocks. With
`min_rows > 1` the whole walk runs before the first block, and its limits raise then.

```python
from child_mortality import iter_cd_ceb_cube

for cube in iter_cd_ceb_cube("data/women.csv", "data/household.csv", max_dims=2):
    pass  # write, send or summarise one cut's cells
```

`cd_ceb_cube`, `load_women` and `load_households` parse the whole file when called. They read the
named file (no glob patterns) and raise `ValueError` if a row has more fields than the header or the
header repeats a name. A `pl.scan_csv` frame of your own is not checked for surplus fields: polars
skips the check when it reads only some of the columns, so call `.collect()` on it before passing it
to `ratio_cube`. `cd_ceb_cube`, `iter_cd_ceb_cube`, `load_women` and `load_households` take
`null_values=` (default `("NA", "")`); see [Null tokens](#null-tokens).

`ratio_cube(data, dimensions, numerator, denominator, *, max_dims=None, min_rows=1,
null_measures="error", on_invalid="error", max_cuts=None, max_cells=None, bins=None, weight=None)`
raises `ValueError` for an empty or duplicated dimension list, a dimension name containing `|` or
equal to an output column name, missing columns, a non-numeric measure, a measure that is also a
dimension, integer measures too large to sum (see [Output schema](#output-schema)), a `max_dims`
or `min_rows` that is not an `int` (a float and a bool are not, nor is a NumPy integer: convert it
with `int()`), `max_dims` outside `1..len(dimensions)`, `min_rows < 1`, an unknown `null_measures`
or `on_invalid`, a `max_cuts` or `max_cells` that is neither None nor a positive integer, a cube
over either limit, invalid `bins` (see [Binning](#binning)), an unusable `weight` (see [Weights](#weights)), or (with
the default `"error"` for each) a null or an invalid value in either measure. `cd_ceb_cube` takes
the same `null_measures`, `on_invalid`, `max_cuts`, `max_cells` and `bins`, and
`require_match=False` and `weighted=False`. The library has no limits unless you set them; the
command line does.
Warnings (rows affected by `drop`, `zero` or `warn`, and unmatched women) are logged at WARNING by
the `child_mortality.cube` and `child_mortality.survey` loggers (with no logging configured, Python
prints them to stderr). The counts that `--report` prints are logged at INFO by the same loggers,
and so are the lines that `--verbose` prints (by `child_mortality.cube`; their records have a
`progress` attribute).

### Null tokens

By default a field that is `NA` or empty is read as missing, in every column. This is a hazard: a
real category spelled `NA` (the country code of Namibia, or "not applicable") is merged with the
truly missing values into one cell, with no notice. `--null-value` (`null_values=` in the library)
names the texts that mean missing instead, and replaces the default:

| Flags | Read as missing | Kept as values |
| --- | --- | --- |
| (none) | `NA`, the empty field | |
| `--null-value ""` | the empty field | `NA` |
| `--null-value NA` | `NA` | the empty field, as an empty string |
| `--null-value - --null-value ""` | `-`, the empty field | `NA` |

A token is the whole field, matched with its case, quoted or not. An empty field, written as
nothing or as `""`, is missing only if `""` is one of the tokens; otherwise it is the empty string,
and so are the fields a short row leaves out. On the command line a token that starts with `-`, and
is neither `-` nor a number, needs an equals sign: `--null-value=--`. The same tokens apply to every
column (for identifiers, see the last point):

* In a dimension, a value that is not a token is a cell of its own and is not counted as a null by
  `--report`. CSV output writes an empty string as `""` and a missing value as nothing; many CSV
  readers do not tell them apart. A column of numbers that holds one (`NA` kept, say) is ordered as
  strings, and it cannot be binned.
* In a measure or a count column, anything that is neither a number nor a token is an error
  naming the column and the first row: an `NA` there stops the run once `NA` is not a token.
* The join keys and `caseid` are identifiers, not categories: `NA` or an empty field in one is
  always missing, so two missing keys never match. A token of digits is not missing there: with
  `--null-value 99`, cluster 99 is still a cluster.

### Weights

Sums are unweighted unless you ask. With `weight="column"` (`--weight COLUMN`) the ratio is

    sum(weight * numerator) / sum(weight * denominator)

`numerator` and `denominator` are then those two weighted sums, both Float64, and the output gains
`weight_sum`, the sum of the weights of the rows counted, after `rows`. The weight column must be
numeric and cannot also be a dimension or a measure, and no dimension may be called `weight_sum`.

`cd_ceb_cube(..., weighted=True)` (`cd-ceb --weighted`) uses the women's file column
`Women's individual sample weight (6 decimals)`, divided by 1,000,000. On the survey data the
overall CD/CEB is then 0.199651 (unweighted: 0.201893).

```sh
uv run child-mortality cd-ceb --women data/women.csv --households data/household.csv \
    -d "Age in 5-year groups" --weighted
```

```python
from child_mortality import cd_ceb_cube

cube = cd_ceb_cube(
    "data/women.csv", "data/household.csv", dimensions=["Age in 5-year groups"], weighted=True
)
```

**`rows`, and so `min_rows`, still count women, not an effective sample size.** Unequal weights
make a weighted estimate less precise than its row count suggests, so a cell that passes
`--min-rows 30` can rest on far less information than 30 equally weighted women. No standard errors
or design effects are computed.

A weight of 0 is allowed: the row counts in `rows` and adds nothing to either sum. A null weight
follows `null_measures`: `error` or `drop`. `zero` is an error for it, because a row of unknown
weight would then count toward `min_rows` and contribute nothing. A NaN, infinite or negative weight
follows `on_invalid`; `warn` keeps it as read.

### Binning

Raw minutes, ages and household sizes make cells too small to read. `--bin` (`bins=` in the
library) replaces a dimension's numbers with intervals:

```sh
uv run child-mortality cd-ceb --women data/women.csv --households data/household.csv \
    -d "Time to get to water source (minutes)" \
    --bin "Time to get to water source (minutes)=0,1,15,30,60"
```

```python
from child_mortality import cd_ceb_cube

water = "Time to get to water source (minutes)"
cube = cd_ceb_cube(
    "data/women.csv",
    "data/household.csv",
    dimensions=[water],
    bins={water: [0, 1, 15, 30, 60]},
)
```

This gives 6 cells: `[0, 1)` (the code for water on premises, see [Data](#data)), `[1, 15)`,
`[15, 30)`, `[30, 60)`, `>= 60` and the missing value.

With edges `a, b, ..., z` the intervals are `< a`, `[a, b)`, ..., `>= z`: each includes its lower
edge and not its upper one. They are ordered as intervals, and only those with rows appear. A null
stays the missing cell; a `NaN` has its own cell, `NaN`, after the intervals. The edges must be
finite numbers in strictly ascending order, the name must be one of the dimensions, and the column
must be numeric or text that reads as numbers; anything else is an error.

Suggested edges for the survey:

| Dimension | Edges | Cells |
| --- | --- | --- |
| `Time to get to water source (minutes)` | `0,1,15,30,60` | 0 (on premises), under 15, 30 and 60 minutes, 60 or longer |
| `Age of head of household` | `25,35,45,55,65` | under 25, ten-year groups, 65 and over |
| `Number of household members` | `4,7,10` | 1-3, 4-6, 7-9, 10 or more |

### Checks

| Check | Applies to | On failure |
| --- | --- | --- |
| A row has no more fields than the header; the header repeats no name. | every file | error |
| The numerator, denominator and weight columns are numeric. | `ratio_cube` | error |
| The absolute values of an integer measure, in the rows left, add up to less than 2<sup>63</sup> (`Sons who have died` and `Daughters who have died` together). Not checked with weights, whose sums are floats. | both | error |
| Counts are whole numbers (NaN and infinity: see below). | the women's file | error |
| No measure or weight is null. | both | `null_measures` (`zero` is an error for a weight) |
| No measure or weight is NaN or infinite; no weight is negative. | both | `on_invalid` |
| No count is negative (`ratio_cube` allows negative and fractional values); no more children died than were born. | the women's file | `on_invalid` |
| Household keys are unique. | the household file | error |
| Every woman has a household. | `cd_ceb_cube` | warning, or error with `require_match` |
| No `caseid` is repeated. | the women's file, if it has `caseid` | counted in the report only |

Values are checked as read. A null is never invalid: `zero` does not turn a missing count into one
that can break a rule, and the known counts are still compared (two sons died of one child born is
invalid even if the daughters' count is missing). A row with both a null and an invalid value is
counted as both and dropped once.

NaN is invalid, not missing: only the [null tokens](#null-tokens) (by default `NA` and empty
fields) are read as null. Clean such values at the
source, or get past them with `on_invalid`: `drop` leaves the rows out, `warn` keeps them.

The household file also has some of the women's columns (country code and phase, ultimate area
unit, month and year of interview). A dimension with such a name, say
`-d "Month of interview"`, is the woman's copy; the household's copy is named with the suffix
`_household`. The two can differ.

## Output schema

One row per cell. Columns, in this order:

| Column | Type | Meaning |
| --- | --- | --- |
| `cut_size` | Int64 | Number of dimensions in the cut. |
| `cut` | String | The cut's dimension names joined with `\|`, in the order given in `dimensions`. |
| one column per dimension | String | The cell's value, written as text; null when the dimension is not in the cut. A null for a dimension that *is* in the cut means a missing value; `cut` disambiguates. |
| `rows` | Int64 | Input rows in the cell, without those left out by `null_measures` or `on_invalid`. |
| `weight_sum` | Float64 | Only with [weights](#weights): the sum of the weights of the rows counted in `rows`. |
| `numerator` | Int64 or Float64 | Sum of the numerator over the rows counted in `rows` (see `null_measures`); with weights, of weight times numerator, Float64. |
| `denominator` | Int64 or Float64 | Sum of the denominator over the rows counted in `rows` (see `null_measures`); with weights, of weight times denominator, Float64. |
| `ratio` | Float64 | `numerator / denominator`; null when the denominator is exactly 0. |

Without [weights](#weights), an integer measure (signed or unsigned, of any width) is summed
exactly, as Int64, so a sum of 73 is written `73` in CSV. A Float or Decimal measure, and any
weighted one, is summed as Float64. Each of the two measures has its own type, the same in every
cell of a cube and in an empty one. An unweighted integer measure whose absolute values add up to
2<sup>63</sup> or more is an error rather than a wrapped sum: that keeps every possible cell in
range, so it can refuse values of mixed sign whose sums would fit.

The type is that of the column as given, whatever the policies leave out: a column that holds a
`NaN` is a float column to `ratio_cube` and `ratio-cube` even if `drop` removes it. The counts of
`cd_ceb_cube` are integers by definition, so there, without weights, only a NaN or infinite count
that `warn` keeps makes the sum that reads it Float64.

Float addition depends on its order, so float sums, and the ratios from them, can differ in the last
digits between runs; integer sums cannot. `ratio` is null only when the denominator is exactly 0: a
float denominator that should cancel out but leaves about 1e-17 (0.1 + 0.2 - 0.3) gives a huge
ratio.

Ordering is deterministic: by `cut_size`, then cut in `itertools.combinations(dimensions, k)`
order, then the cell's values ascending, nulls last. Values are grouped and ordered in their own
type and written as text only in the output:

* numbers numerically; `-0.0` and `0.0` are one cell, and `NaN` is one cell after the numbers;
* an Enum in its declared order;
* `false` before `true`; dates and times by time;
* strings as strings, and so are Categorical values (a Categorical's own order depends on which
  value was seen first);
* a Struct is grouped and ordered by its text.

A CSV has only text. So in the CLI and in `cd_ceb_cube`, a dimension whose values are all plain
integers or decimals (digits, with an optional sign and decimal point) is ordered by number:
household size runs 1, 2, ... 24. Its text is kept as in the file, so `1`, `01` and `1.0` are three
cells, ordered among themselves as strings (`01`, `1`, `1.0`). A String column of a frame you pass
to `ratio_cube` is ordered as strings; cast it to a number or an Enum for another order.

An empty input, or `min_rows` larger than the table, returns an empty frame with this schema.
`ratio_cube(df, ..., min_rows=m)` equals `ratio_cube(df, ..., min_rows=1)` filtered to
`rows >= m`, including row order: exactly for integer measures without weights, and to
floating-point tolerance for float or weighted ones.

## How it works

1. **Finest-grain pre-aggregation.** One pass over the data groups by all dimensions and keeps
   `rows`, `sum(numerator)`, `sum(denominator)` (with weights, the weighted sums and the sum of
   the weights). Every cut is then rolled up from this table, not from the raw rows. Sums are
   additive, so roll-ups of integer sums are exact.
2. **Roll-ups.** For each cut, group the finest-grain table by the cut's columns and add up
   the measures.
3. **Anti-monotone pruning (`min_rows > 1`).** The cuts are walked depth first through the
   set-enumeration tree: a cut's children add one dimension that comes *before* its first one in
   the dimension list. This preorder (colexicographic) visits every subset of a cut before the cut
   itself. A child is skipped, with its whole subtree, when any of its (k-1)-sub-cuts has no
   frequent cell; that test is a few set lookups, so no candidate cut is generated except as a
   child of a frequent one, and there is no C(n, k) enumeration. Every sub-cut of a child other
   than its parent precedes the parent, so a frequent cut knows its candidate children before
   visiting any of them; if it has some, it hands them a source restricted to the columns of the
   dimensions those children add (all its subtree can read) and to its own frequent cells (one
   semi-join, nulls compare equal so a missing value is a cell of its own). The children roll up
   that smaller source instead of the whole finest-grain table. A semi-join costs about as much as
   a roll-up of the same source, so it is made only when the source rows it drops, times the
   number of candidate children, reach the size of the source; otherwise the children read the
   unrestricted rows and a deeper cut drops them. A cut with no candidate child makes no
   semi-join. At most `max_dims` restricted sources are alive at once. The walk's order is not the
   output order, so per-cut results are kept until it ends and then handed on in the documented
   order, each released as it goes. If `min_rows` exceeds the total row count nothing is computed.
4. **Full cube (`min_rows == 1`).** Nothing is pruned or restricted: every cut rolls up from the
   finest-grain table on its own, so the cuts are taken in the documented order and each can be
   written out and dropped before the next.

Complexity notes: with `n` dimensions and `max_dims = m` there are `sum(C(n, k) for k in 1..m)`
cuts (511 for n = 9, m = 9). The number of cells in a cut is bounded by the number of distinct
value combinations of its dimensions, and the exhaustive work is bounded by cuts times the size of
the finest-grain table, which is at most the number of input rows and in practice much smaller for
low-cardinality dimensions. With `min_rows > 1` the work follows the output instead: a cut costs
one roll-up of its parent's restricted source plus at most one semi-join, only cuts whose every
sub-cut is frequent are rolled up (plus one cheap lookup per dimension for each frequent cut), and
memory is the finest-grain table, at most `max_dims` restricted copies of it, and the output.
With `min_rows == 1` the output counts only if it is collected (`ratio_cube`), not when it is taken
block by block.

On 50 dimensions of which 10 are binary and 40 have 5,000 values, 80,000 rows and `min_rows=100`
(1,022 frequent cuts, every subset of the binary dimensions up to 9 of them; 58,024 cells) it
takes about 2 s and 0.4 GB. `benchmarks/pruning.py` reproduces these numbers
(`uv run python benchmarks/pruning.py`; not part of the test run).

## Results on the survey data

CD/CEB by `Age in 5-year groups` (`--max-dims 1`, unweighted):

| Age group | Women | Children died | Children ever born | CD/CEB |
| --- | ---: | ---: | ---: | ---: |
| 15-19 | 2,041 | 73 | 537 | 0.1359 |
| 20-24 | 1,371 | 243 | 1,725 | 0.1409 |
| 25-29 | 1,357 | 567 | 3,517 | 0.1612 |
| 30-34 | 1,110 | 801 | 4,389 | 0.1825 |
| 35-39 | 1,108 | 1,177 | 5,490 | 0.2144 |
| 40-44 | 644 | 794 | 3,589 | 0.2212 |
| 45-49 | 717 | 1,123 | 4,419 | 0.2541 |

Overall CD/CEB over all 8,348 women: 4,778 / 23,666 = **0.2019** (weighted: 0.1997). Older mothers have higher
CD/CEB because their children have had longer exposure to risk.

Cost of the full nine-dimension cube (511 cuts), measured in-process with `cd_ceb_cube` (CSV
reading, join and cube; excludes writing output), polars on a laptop, three runs each
(five for the memory; here and above, 1 MB is 10^6 bytes):

| Run | Output rows | Time | Peak RSS |
| --- | ---: | ---: | ---: |
| all 9 dims, `min_rows=1` | 1,546,271 | 0.6 s | about 400 MB |
| all 9 dims, `--min-rows 2` | 568,579 | 0.5 s | about 225 MB |
| all 9 dims, `--min-rows 30` | 11,706 | 0.25 s | about 140 MB |
| all 9 dims, `--min-rows 100` | 2,447 | 0.17 s | about 135 MB |

Compared with computing the whole cube and filtering (0.55 s, about 690 MB for the cube step
alone), the thresholded run is about 1.2x faster at `--min-rows 2` and about 1.6x, 3x and 5x
faster at 5, 30 and 100 (`benchmarks/pruning.py`, best of three runs).

With `--min-rows 30` the largest surviving cut has 6 dimensions (cells per cut size 1..6: 135,
1,517, 4,212, 4,192, 1,526, 124). Absolute numbers depend on the machine, core count and polars
version; read the ratios (output size, memory) rather than the seconds.

## Data

| File | Rows | Notes |
| --- | ---: | --- |
| `data/women.csv` | 8,348 | One row per woman (23 columns). |
| `data/household.csv` | 6,290 | One row per household. |
| `data/subset_women.csv` | 4 | Small sample of the women's file. |

Two conventions in these files matter when reading a cube:

* `Time to get to water source (minutes)` is 0 for water on premises, so a 0 is not simply a very
  short trip: every household with water piped into the dwelling (69), piped to the yard or plot
  (130) or from rainwater (50) has 0. They are 249 of the 636 households with 0. The others use
  another source, most often a protected well (209), and the file does not say whether it is on
  premises as well. Keep 0 in a bin of its own.
* `Age of head of household` runs from 15 to 95. 95 looks like a top code, "95 or older".

These are the DHS Program model dataset (a public teaching dataset with a synthetic country code,
"ZZ"). Women join to households on `Cluster number` + `Household number`; the key is unique in
the household file (checked at load; duplicates raise `ValueError`), and every woman matches. The
join is a left join, so unmatched women are kept, with null household columns and a warning.

Both files have an unnamed leading pandas index column, which is dropped on load. The literal `NA`
and empty fields are read as null (by default; see [Null tokens](#null-tokens)). A row with more
fields than the header stops the load, as does a header that repeats a name. A null dimension value
is its own cell (for example, `Time to get to water source (minutes)` is null for 161 women: 148
empty and 13 `NA`). The three count columns have no nulls in the shipped files. A null count is not
silently read as 0, because that would sum a numerator and a denominator over different women. The
policy (`null_measures`, `--null-measures`) is applied to the three count columns of the women's
file, before `Children died` (sons plus daughters who died) is derived. By default (`error`) a null
count is an error naming the column as it appears in the women's file, the number of women affected
and the first one's row in that file (1-based, header not counted). `drop` excludes a woman with any
unknown count from `rows`, the numerator and the denominator (complete-case); `zero` reads each
unknown count as 0, so a woman with one unknown death count still adds the other. For `drop` and
`zero` the number of women with an unknown count is reported. 2,187 women have zero children ever
born; they count in `rows` and add 0 to both sums.

Assumptions and caveats:

- By default sums are unweighted, so results describe the sample, not the population. `--weighted`
  applies the women's sample weight (see [Weights](#weights)); it gives no measure of sampling
  error, and `min_rows` still counts women.
- CD/CEB is a crude proxy: it mixes children of different ages and exposure, and it is not a
  direct under-5 mortality rate.

## Development

```sh
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
uv run mypy src tests benchmarks
```

The code targets Python 3.15 and uses: PEP 810 explicit lazy imports (`lazy import polars as
pl`), PEP 695 `type` aliases, PEP 758 bracketless `except A, B:`, and PEP 649 deferred annotation
evaluation (no `from __future__ import annotations`).

```
src/child_mortality/
    cube.py       ratio_cube: validation, pre-aggregation, roll-ups, pruning walk
    survey.py     CSV loaders, women-household join, cd_ceb_cube, survey constants
    cli.py        argparse CLI (cd-ceb, ratio-cube)
    __main__.py   python -m child_mortality
tests/            pytest suite
benchmarks/       pruning.py: time and peak RSS vs compute-all-then-filter (not run by pytest)
data/             DHS model dataset CSVs
docs/             RELEASING.md
.github/workflows/  ci.yml, release.yml
```

## CI and releases

CI (`.github/workflows/ci.yml`) runs lint, format, type checks, tests (Linux, Windows and the lowest
supported polars) and a package build with a wheel smoke test on pull requests and on pushes to
`main`. Tests on macOS run on `main` and in releases, not on pull requests, because macOS runners
can queue for a long time. To test a branch on macOS before merging it, start CI by hand:
`gh workflow run ci.yml --ref <branch>`. Releases are cut from semver tags (`vX.Y.Z`): `release.yml`
verifies the tag matches the project version and is on `main`, runs the whole CI workflow on that
commit, and creates a GitHub Release from the wheel CI tested. Publishing to PyPI is opt-in
(repository variable `PUBLISH_TO_PYPI`) and needs reviewer approval. A manual run is a dry run
unless you turn that off. See [docs/RELEASING.md](https://github.com/evonnec/child_mortality/blob/main/docs/RELEASING.md).

## License

GPL-3.0-or-later. See [LICENSE](https://github.com/evonnec/child_mortality/blob/main/LICENSE).
