"""The data viewer: the files of a recording in one window, linked in time.

The images (two-photon, widefield, eye, video) and the aux traces share one time cursor. The files are
never changed, and only the images that are looked at are read. ``python -m calliopy.dataviewer FILE...``
opens the window, :func:`launch_viewer` does so from another program without waiting for it. The
window needs the extra ``gui`` (PySide6, pyqtgraph and imageio-ffmpeg), which is imported only when it opens.
"""

from ._analysis import Progress, area_activity, average
from ._engine import (
    Position,
    RecordingFiles,
    Trace,
    group_files,
    load_channels,
    load_traces,
    mean_image,
)
from ._export import save_areas, save_png, save_tiff, save_video

__all__ = [
    "Position",
    "Progress",
    "RecordingFiles",
    "Trace",
    "area_activity",
    "average",
    "follow_opening",
    "group_files",
    "launch_viewer",
    "load_channels",
    "load_traces",
    "mean_image",
    "open_viewer",
    "save_areas",
    "save_png",
    "save_tiff",
    "save_video",
]


def open_viewer(paths, parent=None, *, adata_file=None, stack_ids=None):
    """A viewer window (``QMainWindow``) with these files, shown. New in Python.

    ``paths``: the files to show, see :func:`group_files`. There has to be a ``QApplication`` with the
    lab style applied. The images of a recording are matched in time by
    :func:`calliopy.data.open_recording`; ``adata_file`` and ``stack_ids``, for the registration, are
    passed on to it.
    """
    from ._window import ViewerWindow

    window = ViewerWindow(paths, parent, adata_file=adata_file, stack_ids=stack_ids)
    window.show()
    return window


def follow_opening(stdout, tell) -> bool:
    """Read the ``stdout`` of an attached viewer (:func:`launch_viewer`) until it closes.

    ``tell(what, percent)`` while the first recording opens: what is read, in words, and percent, None if it is not known;
    ``tell(None, 100)`` when that has ended. Returns whether it has ended.
    """
    import json

    ended = False
    for line in stdout:
        try:
            what, percent = json.loads(line)
        except (ValueError, TypeError):
            continue  # something else was printed
        if not ended:
            ended = what is None
            tell(what, percent)
    return ended


def launch_viewer(paths, *, adata_file=None, stack_ids=None, attached=False):
    """Open the viewer as a program of its own and return at once (``subprocess.Popen``).

    Arguments as for :func:`open_viewer`. ``attached``: the viewer closes when the ``stdin`` of the process that is
    returned is closed, or when this program ends; otherwise it stays open. Its ``stdout`` then tells how the opening
    goes on and has to be read (:func:`calliopy.dataviewer.follow_opening`). Raises :class:`ImportError` when the extra ``gui`` is not
    installed, and :class:`ValueError` without files.
    """
    import subprocess
    import sys
    from importlib.util import find_spec

    files = [str(p) for p in paths]
    if not files:
        raise ValueError("no files to show")
    missing = [name for name in ("PySide6", "pyqtgraph", "imageio_ffmpeg") if find_spec(name) is None]
    if missing:
        raise ImportError(f"the data viewer needs {' and '.join(missing)} (the extra 'gui' of calliopy)")
    options = [f"--adata={adata_file}"] if adata_file is not None else []
    if stack_ids is not None:
        options.append("--stacks=" + ",".join(str(int(i)) for i in stack_ids))
    command = [sys.executable, "-m", "calliopy.dataviewer", *options]
    if attached:
        return subprocess.Popen([*command, "--attached", *files], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    return subprocess.Popen([*command, *files])
