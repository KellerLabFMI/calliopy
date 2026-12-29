"""calliopy: Keller lab core code (Python port of calliope)."""

import os
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("calliopy")
except PackageNotFoundError:  # source tree that has not been installed
    __version__ = "0.0.0+unknown"

if os.environ.get("CALLIOPY_RAW_DATA_DIR"):
    from .protect import protect_raw_data as _protect

    _protect(os.environ["CALLIOPY_RAW_DATA_DIR"])  # whichever function is called
