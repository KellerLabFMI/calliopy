"""For tests that play the acquisition: they put raw files where calliopy itself never writes."""

import contextlib

from calliopy import protect


@contextlib.contextmanager
def raw_data_open():
    kept, protect._raw[:] = protect._raw[:], []
    try:
        yield
    finally:
        protect._raw[:] = kept
