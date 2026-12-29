"""The data viewer: the files of a recording in one window, linked in time.

The images (two-photon, widefield, eye, video) and the aux traces share one time cursor. Nothing is
written, and only the images that are looked at are read. ``python -m calliopy.dataviewer FILE...``
opens the window, :func:`launch_viewer` does so from another program without waiting for it. The
window needs the extra ``gui`` (PySide6 and pyqtgraph), which is imported only when it opens.
"""

from ._engine import (
    Position,
    RecordingFiles,
    Trace,
    group_files,
    load_channels,
    load_traces,
    mean_image,
)

__all__ = [
    "Position",
    "RecordingFiles",
    "Trace",
    "group_files",
    "launch_viewer",
    "load_channels",
    "load_traces",
    "mean_image",
    "open_viewer",
]


def open_viewer(paths, parent=None):
    """A viewer window (``QMainWindow``) with these files, shown. New in Python.

    ``paths``: the files to show, see :func:`group_files`. There has to be a ``QApplication`` with the
    lab style applied. The images of a recording are matched in time by
    :func:`calliopy.data.open_recording`.
    """
    from ._window import ViewerWindow

    window = ViewerWindow(paths, parent)
    window.show()
    return window


def launch_viewer(paths):
    """Open the viewer as a program of its own and return at once (``subprocess.Popen``).

    ``paths``: as for :func:`open_viewer`. Raises :class:`ImportError` when the extra ``gui`` is not
    installed, and :class:`ValueError` without files.
    """
    import subprocess
    import sys
    from importlib.util import find_spec

    files = [str(p) for p in paths]
    if not files:
        raise ValueError("no files to show")
    missing = [name for name in ("PySide6", "pyqtgraph") if find_spec(name) is None]
    if missing:
        raise ImportError(f"the data viewer needs {' and '.join(missing)} (the extra 'gui' of calliopy)")
    return subprocess.Popen([sys.executable, "-m", "calliopy.dataviewer", *files])
