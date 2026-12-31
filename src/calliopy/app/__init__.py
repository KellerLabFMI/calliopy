"""The calliopy window, and processing experiments by ExpID (calliope ``04_Calliope`` and ``kalliope.mlapp``).

A :class:`Site` holds the data locations and the ExpLog. The batch functions
(:func:`register_exp`, :func:`fix_registration`, :func:`calc_act`,
:func:`adata_check`) do for a list of ExpIDs what
calliopy's data buttons do. :class:`CalliopySession` is the state behind the Data tab of the
calliopy window; :func:`list_mice` and :func:`record_observations` are behind its Mice tab, :func:`run` opens the window (also ``python -m calliopy``).
"""

from ._chain import (
    Next,
    ToCheck,
    confirm_registration,
    last_rounds,
    next_step,
    note_copied,
    raw_problem,
    run_chain,
    to_check,
)
from ._dispatch import (
    ExpResult,
    adata_check,
    calc_act,
    fix_registration,
    inspect_adata,
    register_exp,
)
from ._mice import Mouse, RecordResult, list_mice, record_observations, suggest_mouse_name
from ._session import (
    BATCH_CHOICES,
    FIX_REG_METHODS,
    TAB_FUNCTIONS,
    CalliopySession,
    WidCheckFrames,
    code_name,
)
from ._site import (
    ENV_ADATA_DIR,
    ENV_EXPLOG,
    ENV_RAW_DATA_DIR,
    Account,
    ProjectDefaults,
    SaveReport,
    Site,
)

__all__ = [
    "BATCH_CHOICES",
    "ENV_ADATA_DIR",
    "ENV_EXPLOG",
    "ENV_RAW_DATA_DIR",
    "FIX_REG_METHODS",
    "TAB_FUNCTIONS",
    "Account",
    "CalliopySession",
    "CalliopyWindow",
    "ExpResult",
    "Mouse",
    "Next",
    "ProjectDefaults",
    "RecordResult",
    "SaveReport",
    "Site",
    "ToCheck",
    "WidCheckFrames",
    "adata_check",
    "calc_act",
    "code_name",
    "confirm_registration",
    "fix_registration",
    "inspect_adata",
    "last_rounds",
    "list_mice",
    "next_step",
    "note_copied",
    "raw_problem",
    "record_observations",
    "register_exp",
    "run",
    "run_chain",
    "suggest_mouse_name",
    "to_check",
]


def run(site=None, *, raw_data_dir=None, adata_dir=None, explog=None, missing="error", block=True,
        dialogs=None, threaded=True, animation=True):
    """Open the calliopy window (Data tab), MATLAB ``kalliope``.

    ``site`` is a :class:`Site`; without it the locations come from ``raw_data_dir``,
    ``adata_dir`` and ``explog`` or, for those not given, from the environment variables
    ``CALLIOPY_RAW_DATA_DIR``, ``CALLIOPY_ADATA_DIR`` and ``CALLIOPY_EXPLOG``. ``missing='skip'``
    starts with "process present stacks only" checked; ``block=False`` returns without
    running the event loop (:meth:`CalliopyWindow.mainloop` does it). Returns the
    :class:`CalliopyWindow`. PySide6 is imported only when this is called.
    ``animation=False`` leaves out the wings that open before the window is there and fold after it.
    """
    if site is None:
        site = Site.from_env(raw_data_dir=raw_data_dir, adata_dir=adata_dir, explog=explog)
    if animation:
        from ..symbol import open_calliopy

        open_calliopy()
    from ._window import run as _run

    return _run(site, missing=missing, block=block, dialogs=dialogs, threaded=threaded, animation=animation)


def __getattr__(name):
    if name == "CalliopyWindow":
        from ._window import CalliopyWindow

        return CalliopyWindow
    raise AttributeError(f"module 'calliopy.app' has no attribute {name!r}")
