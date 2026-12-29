"""kalliope: processing experiments by ExpID (calliope ``04_Calliope`` and ``kalliope.mlapp``).

A :class:`Site` holds the data locations and the ExpLog. The batch functions
(:func:`register_exp`, :func:`calc_act`, :func:`adata_check`) do for a list of ExpIDs what
kalliope's data buttons do. :class:`KalliopeSession` is the state behind the Data tab of the
kalliope window; :func:`list_mice` and :func:`record_observations` are behind its Mice tab, :func:`run` opens the window (also ``python -m calliopy.kalliope``).
"""

from ._dispatch import ExpResult, adata_check, calc_act, inspect_adata, register_exp
from ._mice import Mouse, RecordResult, list_mice, record_observations, suggest_mouse_name
from ._session import (
    BATCH_CHOICES,
    FIX_REG_METHODS,
    TAB_FUNCTIONS,
    KalliopeSession,
    WidCheckFrames,
    parse_exp_ids,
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
    "ExpResult",
    "KalliopeSession",
    "KalliopeWindow",
    "Mouse",
    "ProjectDefaults",
    "RecordResult",
    "SaveReport",
    "Site",
    "WidCheckFrames",
    "adata_check",
    "calc_act",
    "inspect_adata",
    "list_mice",
    "parse_exp_ids",
    "record_observations",
    "register_exp",
    "run",
    "suggest_mouse_name",
]


def run(site=None, *, raw_data_dir=None, adata_dir=None, explog=None, missing="error", block=True, master=None,
        dialogs=None, threaded=True):
    """Open the kalliope window (Data tab), MATLAB ``kalliope``.

    ``site`` is a :class:`Site`; without it the locations come from ``raw_data_dir``,
    ``adata_dir`` and ``explog`` or, for those not given, from the environment variables
    ``CALLIOPY_RAW_DATA_DIR``, ``CALLIOPY_ADATA_DIR`` and ``CALLIOPY_EXPLOG``. ``missing='skip'``
    starts with "process present stacks only" checked; ``block=False`` returns without
    running the Tk main loop. Returns the :class:`KalliopeWindow`. tkinter is imported only
    when this is called.
    """
    from ._window import run as _run

    return _run(site, raw_data_dir=raw_data_dir, adata_dir=adata_dir, explog=explog, missing=missing, block=block,
                master=master, dialogs=dialogs, threaded=threaded)


def __getattr__(name):
    if name == "KalliopeWindow":
        from ._window import KalliopeWindow

        return KalliopeWindow
    raise AttributeError(f"module 'calliopy.kalliope' has no attribute {name!r}")
