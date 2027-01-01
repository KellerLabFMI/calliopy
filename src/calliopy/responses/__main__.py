"""``python -m calliopy.responses FILE``: what the cells of a merged dataset respond to."""

from __future__ import annotations

import argparse
import logging
import threading


def main(argv=None) -> int:
    """Command line entry point (see ``python -m calliopy.responses --help``)."""
    p = argparse.ArgumentParser(prog="python -m calliopy.responses",
                                description="Show what the cells or ROIs of a merged dataset respond to. Nothing is written.")
    p.add_argument("file", metavar="FILE", help="merged dataset or metafile (.h5 or .mat)")
    p.add_argument("--attached", action="store_true", help="close when the standard input is closed")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] - %(message)s", datefmt="%H:%M:%S")

    from .. import _qt as qt
    from ..dataviewer.__main__ import _quit_with_the_other
    from . import open_responses

    app = qt.application()
    if args.attached:
        threading.Thread(target=_quit_with_the_other, args=(app,), daemon=True).start()
    window = open_responses(args.file)
    code = app.exec()
    del window
    return code


if __name__ == "__main__":
    raise SystemExit(main())
