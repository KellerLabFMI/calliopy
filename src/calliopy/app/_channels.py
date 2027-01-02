"""The imaging channels of an experiment.

Which channels were recorded is in the names of the raw files (``S1-T<stack>_ch525.bin``). What cannot be seen there, which
of them is the primary one and whether each shows activity or structure, belongs to the exp group code of the experiment.
With one channel there is nothing to say: it is the primary one, and shows activity unless its code says otherwise.
MATLAB has the names of the channels in the settings of each project (``getProjDef``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

__all__ = ["ACTIVITY", "STRUCTURAL", "Channel", "channel_choices", "channel_details", "channel_labels", "channels_of_row", "channels_text", "recorded"]

ACTIVITY, STRUCTURAL = "activity", "structural"
DEFAULT = "ch525"
_IMAGES = re.compile(r"_(ch\d+|min)\.(?:bin|wid|avi)")
_SETTINGS = re.compile(r"_(ch\d+|min)\.(?:ini|wii)")


class Channel(NamedTuple):
    """An imaging channel: its name in the file names, and ``'activity'``, ``'structural'``, or ``''`` if nobody has said it."""

    name: str
    type: str = ""


def recorded(ends: Iterable[str]) -> list[str]:
    """The channels among what follows ``S1-T<stack>`` in file names, ``ch525`` first, then by number.

    Without images (raw data that is deleted), those that have a file with settings.
    """
    ends = list(ends)
    for pattern in (_IMAGES, _SETTINGS):
        if names := {m[1] for e in ends if (m := pattern.fullmatch(e))}:
            return sorted(names, key=lambda n: (n != DEFAULT, not n.startswith("ch"), int(n[2:]) if n.startswith("ch") else 0))
    return []


def channels_of_row(row: Mapping[str, Any]) -> tuple[Channel, ...] | None:
    """The channels of an exp group code as the ExpLogClient gives them, the primary one first; empty if nobody has said it.

    None if the ExpLog does not keep channels.
    """
    if "channels" not in row:
        return None
    return tuple(Channel(str(c["channel"]), str(c["type"])) for c in row["channels"] or ())


def channel_details(row: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Everything else that the ExpLog keeps about the channels of an exp group code, by channel, also what calliopy does not know."""
    return {str(c["channel"]): {k: v for k, v in c.items() if k not in ("channel", "type")} for c in row.get("channels") or ()}


def channel_labels(row: Mapping[str, Any]) -> dict[str, str]:
    """What else an exp group code says about its channels, for people: ``{'ch525': 'GCaMP8m, in Cux2, by Cux2-Cre'}``."""
    found = {str(c["channel"]): ", ".join(word + str(c[key]) for key, word in (("indicator", ""), ("celltype", "in "), ("labeledby", "by "))
                                          if c.get(key)) for c in row.get("channels") or ()}
    return {name: text for name, text in found.items() if text}


def says(channels: Sequence[Channel] | None, names: Iterable[str]) -> bool:
    """Whether the ``channels`` of a code say something about each of these."""
    return {c.name for c in channels or ()}.issuperset(names)


def channels_text(channels: Sequence[Channel]) -> str:
    """For people: ``ch525 activity (primary), ch610 structural``."""
    return ", ".join(f"{c.name} {c.type}{' (primary)' if not i and len(channels) > 1 else ''}" for i, c in enumerate(channels))


def channel_choices(names: Sequence[str]) -> list[tuple[Channel, ...]]:
    """What can be said about channels that were recorded together, the most common first."""
    out = []
    for first, other in ((ACTIVITY, STRUCTURAL), (ACTIVITY, ACTIVITY), (STRUCTURAL, STRUCTURAL)):
        out += [(Channel(p, first), *(Channel(n, other) for n in names if n != p)) for p in names]
    return out
