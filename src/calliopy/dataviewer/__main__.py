"""``python -m calliopy.dataviewer FILE...``: open the data viewer."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def main(argv=None) -> int:
    """Command line entry point (see ``python -m calliopy.dataviewer --help``)."""
    p = argparse.ArgumentParser(prog="python -m calliopy.dataviewer",
                                description="Show the files of a recording linked in time. Nothing is written.")
    p.add_argument("files", nargs="+", metavar="FILE",
                   help="images (.bin, .wid, .eye, .vid, ...), aux (.lvd) and text files of one or more recordings")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] - %(message)s", datefmt="%H:%M:%S")

    from PySide6.QtWidgets import QApplication

    from ..labstyle import apply_plot_style, apply_style
    from ..protect import protect_raw_data
    from . import open_viewer

    protect_raw_data(*{Path(f).absolute().parent for f in args.files})
    app = QApplication(sys.argv[:1])
    apply_style(app)
    apply_plot_style()
    window = open_viewer(args.files)
    code = app.exec()
    del window
    return code


if __name__ == "__main__":
    raise SystemExit(main())
