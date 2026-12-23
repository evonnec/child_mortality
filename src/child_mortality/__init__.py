"""Ratio metrics for every dimensional cut of a table.

The names in ``__all__``, the command line and the output schema are the public contract; every
other name, in the submodules too, is internal.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("child-mortality")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0+unknown"

from child_mortality.cube import iter_ratio_cube, ratio_cube
from child_mortality.survey import (
    DIMENSIONS,
    cd_ceb_cube,
    iter_cd_ceb_cube,
    load_households,
    load_women,
)

__all__ = [
    "DIMENSIONS",
    "__version__",
    "cd_ceb_cube",
    "iter_cd_ceb_cube",
    "iter_ratio_cube",
    "load_households",
    "load_women",
    "ratio_cube",
]
