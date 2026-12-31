"""``python -m calliopy.dataviewer FILE...``: open the data viewer."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path


def _quit_with_the_other(app) -> None:
    """Close the viewer when the program that opened it closes the pipe, or has ended."""
    from PySide6.QtCore import QMetaObject, Qt

    while os.read(0, 1024):
        pass
    for _ in range(20):  # again and again: a window that is just being built is not reached by the first one
        QMetaObject.invokeMethod(app, "quit", Qt.ConnectionType.QueuedConnection)
        time.sleep(0.5)
    os._exit(0)  # something still holds it up, and the user wants it closed


def _tell(what: str | None, percent: int | None) -> None:
    """One line for :func:`calliopy.dataviewer.follow_opening`."""
    try:
        print(json.dumps([what, percent]), flush=True)
    except OSError:  # the other program has ended
        pass


def main(argv=None) -> int:
    """Command line entry point (see ``python -m calliopy.dataviewer --help``)."""
    p = argparse.ArgumentParser(prog="python -m calliopy.dataviewer",
                                description="Show the files of a recording linked in time. Nothing is written.")
    p.add_argument("files", nargs="+", metavar="FILE",
                   help="images (.bin, .wid, .eye, .vid, ...), aux (.lvd) and text files of one or more recordings")
    p.add_argument("--adata", metavar="FILE",
                   help="adata file of the experiment; two-photon images are shown as registered")
    p.add_argument("--stacks", metavar="ID,ID,...", type=lambda text: [int(i) for i in text.split(",")],
                   help="all stack IDs of the experiment in the order of the ExpLog (default: only that of the files)")
    p.add_argument("--attached", action="store_true", help="close when the standard input is closed")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] - %(message)s", datefmt="%H:%M:%S")

    from PySide6.QtWidgets import QApplication

    from ..labstyle import apply_plot_style, apply_style
    from ..protect import protect_raw_data
    from . import open_viewer

    protect_raw_data(*{Path(f).absolute().parent for f in args.files})
    app = QApplication(sys.argv[:1])
    if args.attached:
        threading.Thread(target=_quit_with_the_other, args=(app,), daemon=True).start()
    apply_style(app)
    apply_plot_style()
    window = open_viewer(args.files, adata_file=args.adata, stack_ids=args.stacks)
    if args.attached:
        last = []

        def opening_at(what, percent):
            if last != [what, percent]:
                last[:] = what, percent
                _tell(what, None if percent < 0 else percent)

        window.opening_at.connect(opening_at)
        window.opening_ended.connect(lambda: _tell(None, 100))
    code = app.exec()
    del window
    return code


if __name__ == "__main__":
    raise SystemExit(main())
