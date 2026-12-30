"""Behaviour processing by ExpID: the ExpLog and file shell of calliope
``10_Behavior/preprocess_owl.m`` as called by ``04_Calliope/kalliope_callback_register_exp.m``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from ..behavior import preprocess_owl, save_preprocess_owl_results
from ..io import adata_file_in, adata_file_path
from ._site import Site

__all__ = ["owl_video_path", "preprocess_owl_exp"]

log = logging.getLogger(__name__)

_MISSING = ("error", "skip")


def owl_video_path(site: Site, exp_id: int) -> Path:
    """``<raw_data_dir>/<user>/<animal>/S1-T<exp_id>_owl.avi`` (the file need not exist).

    The overhead-camera file is named after the ExpID, not after the stacks of the
    experiment, as in MATLAB ``preprocess_owl.m``.
    """
    info = site.exp_info(int(exp_id))
    return Path(site.raw_data_dir) / str(info["userID"]) / str(info["mouse_id"]) / f"S1-T{int(exp_id)}_owl.avi"


def _existing_adata(adata_dir: Path, user: str, mouse: str, exp_id: int) -> Path | None:
    """MATLAB ``find_adata_file(ExpID, adata_dir)``: the adata file of an experiment, or None.

    ``Adata-S1-T<ExpID>.h5`` or ``.mat`` in ``<adata_dir>/<user>/<mouse>``, else the first file below
    that folder (recursive, as ``dirrec``) whose path contains the ExpID digits.

    ``01_DataManagement/find_adata_file.m`` is marked obsolete in its own header (in favour
    of ``get_adata_filename``), but ``preprocess_owl.m`` still calls it at r2003, so its
    rule is the one kept here.
    """
    folder = Path(adata_dir) / user / mouse
    direct = adata_file_in(folder, exp_id)
    if direct.is_file():
        return direct
    if not folder.is_dir():
        return None
    key = str(int(exp_id))
    for root, _dirs, files in os.walk(folder):
        for name in sorted(files):
            rel = os.path.relpath(os.path.join(root, name), folder)
            if key in rel:
                return Path(root) / name
    return None


def preprocess_owl_exp(site: Site, exp_id: int, *, missing: str = "error", frames=None) -> Path | None:
    """Track the mouse in the overhead-camera video of an experiment and write its adata file.

    Port of calliope ``10_Behavior/preprocess_owl.m`` (the ExpID shell around
    :func:`calliopy.behavior.preprocess_owl` and
    :func:`calliopy.behavior.save_preprocess_owl_results`), as run by kalliope's
    "Register data" button (``04_Calliope/kalliope_callback_register_exp.m``) for
    experiments with an ``owl.avi`` file.

    Steps as in MATLAB: look up user and animal in the ExpLog; if the experiment already
    has an adata file, log "Adata file already exists. Skipping." and return it unchanged;
    read ``<raw>/<user>/<animal>/S1-T<ExpID>_owl.avi``; track the mouse (threshold 20,
    components of at least 50 pixels, median of 50 frames as background); create
    ``<adata>/<user>/<animal>/Adata-S1-T<ExpID>.h5`` or ``.mat`` holding the variable ``owl``.

    Parameters
    ----------
    site : Site
        Data locations and ExpLog. Uses ``site.exp_info``, ``site.raw_data_dir`` and
        ``site.adata_dir``.
    exp_id : int
        Experiment ID.
    missing : {'error', 'skip'}, default 'error'
        What to do when the video file is absent: raise :class:`FileNotFoundError` (MATLAB
        fails in ``VideoReader``), or log a warning and return None without writing
        anything. MATLAB reads only the file named after the ExpID; files of the other
        stacks of the experiment are never read, so a partial raw-data copy that holds the
        ExpID's video gives the complete MATLAB result.
    frames : array_like, optional
        Frame source used instead of the video file, as accepted by
        :func:`calliopy.behavior.preprocess_owl` (``(height, width, 3, n_frames)`` or
        ``(height, width, n_frames)`` ``uint8``, indexable per frame). When given, the
        video file is not opened.

    Returns
    -------
    pathlib.Path or None
        The adata file: the new one, or the existing one when the experiment was skipped.
        None when the video is absent and ``missing='skip'``.

    Raises
    ------
    FileNotFoundError
        The video is absent and ``missing='error'``.
    NotImplementedError
        The video uses a compression the reader cannot decode (Motion-JPEG and
        uncompressed 24-bit are supported).
    ValueError
        ``missing`` is not one of the two values.

    Differences from MATLAB
    -----------------------
    - The video is read by a private AVI reader (Motion-JPEG frames decoded with Pillow)
      instead of ``VideoReader``.
    - ``owl.KP`` is written as a struct with ``mouse_x`` and ``mouse_y`` instead of a
      MATLAB ``table`` (see :func:`calliopy.behavior.save_preprocess_owl_results`), and the
      file's modification log is the one ``calliopy.io`` writes.
    - When the experiment is skipped the existing adata path is returned (MATLAB returns
      nothing). ``missing='skip'`` is new.
    - The search for an existing adata file matches the ExpID in the path below
      ``<adata>/<user>/<animal>``; MATLAB matches it anywhere in the full path, so a digit
      string in the adata root itself could make MATLAB skip every experiment.
    - That search is MATLAB's ``find_adata_file``, which ``preprocess_owl.m`` calls although
      the function is marked obsolete in its header (``get_adata_filename`` replaces it
      elsewhere). The rule ``preprocess_owl.m`` uses is kept; it was not compared with
      ``get_adata_filename``.
    """
    if missing not in _MISSING:
        raise ValueError(f"missing must be one of {_MISSING}, not {missing!r}")
    exp_id = int(exp_id)
    info = site.exp_info(exp_id)
    user, mouse = str(info["userID"]), str(info["mouse_id"])

    existing = _existing_adata(Path(site.adata_dir), user, mouse, exp_id)
    if existing is not None:
        log.info("Adata file already exists. Skipping.")
        return existing
    log.info("Now extracting position data from .owl file %d", exp_id)

    if frames is None:
        from ..behavior._avi import AviFrames

        video = Path(site.raw_data_dir) / user / mouse / f"S1-T{exp_id}_owl.avi"
        if not video.is_file():
            if missing == "skip":
                log.warning("experiment %d: no overhead-camera video %s; nothing written", exp_id, video.name)
                return None
            raise FileNotFoundError(f"experiment {exp_id}: no overhead-camera video {video.name}")
        frames = AviFrames(video)

    result = preprocess_owl(frames)
    path = adata_file_path(site.adata_dir, user, mouse, exp_id)
    return save_preprocess_owl_results(path, result, create_dir=True)
