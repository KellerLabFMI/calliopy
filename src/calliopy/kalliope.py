"""The former name of :mod:`calliopy.app`, for installations that still use it.

"kalliope" is the name of the MATLAB program only. This module will be removed.
"""

from . import app as _app


def __getattr__(name):
    return getattr(_app, name)
