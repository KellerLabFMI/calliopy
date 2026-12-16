"""``python -m calliopy.kalliope``: open the kalliope window (Data tab)."""

from __future__ import annotations

import argparse
import logging


def main(argv=None) -> int:
    """Command line entry point (see ``python -m calliopy.kalliope --help``)."""
    from ._site import ENV_ADATA_DIR, ENV_EXPLOG, ENV_RAW_DATA_DIR

    p = argparse.ArgumentParser(
        prog="python -m calliopy.kalliope",
        description="kalliope (Data tab): browse experiments by user, project and mouse, "
                    "register them, calculate activity and check adata.")
    p.add_argument("--raw-data-dir", metavar="DIR",
                   help=f"raw data root <root>/<user>/<animal>/S1-T... (default: ${ENV_RAW_DATA_DIR})")
    p.add_argument("--adata-dir", metavar="DIR",
                   help=f"adata root <root>/<user>/<animal>/Adata-S1-T<exp>.mat (default: ${ENV_ADATA_DIR})")
    p.add_argument("--explog", metavar="FILE",
                   help=f"ExpLog SQLite file or ExpLog MAT-file (default: ${ENV_EXPLOG})")
    p.add_argument("--present-stacks-only", action="store_true",
                   help="start with 'process present stacks only' checked (missing='skip')")
    p.add_argument("--theme", choices=("normal", "dark", "oldschool", "matrix"), default="normal",
                   help="look of the window (can be changed in the window)")
    p.add_argument("--quiet", action="store_true", help="log warnings only")
    args = p.parse_args(argv)
    from ._site import Site

    try:
        site = Site.from_env(raw_data_dir=args.raw_data_dir, adata_dir=args.adata_dir, explog=args.explog)
    except LookupError as err:
        p.error(f"a data location is missing: {err}")
    if not site.raw_data_dir.is_dir():
        p.error(f"the raw data folder does not exist: {site.raw_data_dir}")
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="[%(asctime)s] - %(message)s", datefmt="%H:%M:%S")
    if not site.adata_dir.is_dir():
        logging.getLogger("calliopy.kalliope").warning(
            "the adata folder does not exist yet: %s (it is created when data are registered)", site.adata_dir)
    if site.explog is not None and not site.explog.is_file():
        p.error(f"the ExpLog file does not exist: {site.explog}")

    import matplotlib

    if matplotlib.get_backend().lower() not in ("tkagg", "tkcairo"):
        try:
            matplotlib.use("TkAgg")
        except (ImportError, ValueError):  # pragma: no cover - a non-Tk backend only loses the stack viewer
            logging.getLogger("calliopy.kalliope").warning("matplotlib cannot use TkAgg: Check reg viewers stay hidden")

    from ._window import run

    run(site, missing="skip" if args.present_stacks_only else "error", block=True, theme_name=args.theme)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
