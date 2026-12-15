"""``python -m calliopy.explog EXPLOG_FILE DB_FILE``: write an ExpLog MAT-file into a SQLite database."""

import sys

from ._sqlite import _main

if __name__ == "__main__":
    sys.exit(_main())
