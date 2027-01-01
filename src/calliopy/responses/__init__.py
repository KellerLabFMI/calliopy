"""What the cells of a merged dataset respond to: an overview of all cells or ROIs, and each of them as it was recorded.

One heat map for each event (stimuli, pulses, onsets of running and visual flow) has a row for every cell. Below are the
average response, the single events and the whole trace of the cell that is chosen, and where it is. It takes the place of the cell browser of MATLAB
(``20_MetaData/cell_browser.m``). The file is read one recording after the other and never changed.
``python -m calliopy.responses FILE`` opens the window, :func:`launch_responses` does so from another program without waiting for it.
It needs the extra ``gui``.
"""

from ._engine import Cell, CellData, Dataset, Recording, Response, Summary, event_counts, responses
from ._events import find_events

__all__ = [
    "Cell",
    "CellData",
    "Dataset",
    "Recording",
    "Response",
    "Summary",
    "event_counts",
    "find_events",
    "launch_responses",
    "open_responses",
    "responses",
]


def open_responses(path):
    """The window (:class:`calliopy._qt.Window`) for a merged dataset, shown. New in Python."""
    from ._window import ResponsesWindow

    window = ResponsesWindow(path)
    window.show()
    return window


def launch_responses(path):
    """Open the window as a program of its own and return at once (``subprocess.Popen``).

    It closes when the ``stdin`` of the process that is returned is closed, or when this program ends. Raises :class:`ImportError`
    when the extra ``gui`` is not installed.
    """
    import subprocess
    import sys
    from importlib.util import find_spec

    missing = [name for name in ("PySide6", "pyqtgraph") if find_spec(name) is None]
    if missing:
        raise ImportError(f"the window needs {' and '.join(missing)} (the extra 'gui' of calliopy)")
    return subprocess.Popen([sys.executable, "-m", "calliopy.responses", "--attached", str(path)], stdin=subprocess.PIPE)
