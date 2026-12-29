"""Themes of the kalliope window (ttk styles on the ``clam`` theme).

Only the standard library: the styles are defined on ttk's ``clam`` theme, which honours
colours and borders on every platform (the native Windows and macOS themes ignore most of
them). Plain tk widgets that ttk has no flat equivalent for (``Listbox``, ``Text``) get the
same colours through :func:`style_listbox` and :func:`style_text`.

Four themes (:data:`THEMES`): ``normal`` (flat, light), ``dark`` (flat, dark), ``oldschool``
(the look of MATLAB ``kalliope.mlapp``) and ``matrix`` (black and green terminal). The
ExpIDs list keeps MATLAB's status colours (:data:`calliopy.kalliope._session.COLOURS`) in
the light themes; dark themes use brighter versions of the same hues (:attr:`Palette.status`).
"""

from __future__ import annotations

import sys
import tkinter as tk
import tkinter.font as tkfont
from dataclasses import dataclass, field
from tkinter import ttk

from ._session import COLOURS

PAD = 10


@dataclass(frozen=True)
class Palette:
    """Colours and font choice of one theme."""

    label: str
    bg: str  # window
    surface: str  # cards, lists
    border: str
    text: str
    muted: str
    accent: str
    accent_hover: str
    accent_pressed: str
    accent_text: str
    select: str  # list selection background
    select_text: str
    secondary: str  # secondary buttons, scroll thumbs
    secondary_hover: str
    secondary_text: str
    disabled_bg: str
    disabled_fg: str
    header_bg: str
    header_fg: str
    header_muted: str
    log_bg: str
    log_fg: str
    mono_ui: bool = False  # monospace font everywhere
    flat_cards: bool = False  # cards without a border
    status: dict[str, str] = field(default_factory=lambda: dict(COLOURS))  # ExpIDs list colours


_BRIGHT = {"green": "#4ade80", "magenta": "#f472d0", "red": "#f87171", "blue": "#60a5fa"}

THEMES: dict[str, Palette] = {
    "normal": Palette(
        label="Normal", bg="#f3f4f6", surface="#ffffff", border="#e1e4e8", text="#1f2328",
        muted="#6b7280", accent="#2563eb", accent_hover="#1d4ed8", accent_pressed="#1e40af",
        accent_text="#ffffff", select="#dbe7fe", select_text="#1f2328", secondary="#eef0f3",
        secondary_hover="#e2e5ea", secondary_text="#1f2328", disabled_bg="#f1f2f4",
        disabled_fg="#a3a9b3", header_bg="#ffffff", header_fg="#1f2328", header_muted="#6b7280",
        log_bg="#ffffff", log_fg="#1f2328"),
    "dark": Palette(
        label="Dark", bg="#16181d", surface="#1f2229", border="#2c3039", text="#e6e8ec",
        muted="#8b93a1", accent="#3b82f6", accent_hover="#2f6fde", accent_pressed="#2559b5",
        accent_text="#ffffff", select="#2a3a5c", select_text="#ffffff", secondary="#2a2e37",
        secondary_hover="#343944", secondary_text="#e6e8ec", disabled_bg="#22252c",
        disabled_fg="#5b616d", header_bg="#16181d", header_fg="#e6e8ec", header_muted="#8b93a1",
        log_bg="#1f2229", log_fg="#cfd3da",
        status={**_BRIGHT, "black": "#e6e8ec"}),
    "oldschool": Palette(  # kalliope.mlapp: dark grey panel, green title, white lists, grey info
        label="Old-school kalliope", bg="#262626", surface="#262626", border="#262626",
        text="#ffffff", muted="#ffffff", accent="#e1e1e1", accent_hover="#e5f1fb",
        accent_pressed="#cce4f7", accent_text="#000000", select="#0078d7", select_text="#ffffff",
        secondary="#e1e1e1", secondary_hover="#e5f1fb", secondary_text="#000000",
        disabled_bg="#cccccc", disabled_fg="#838383", header_bg="#262626", header_fg="#64d413",
        header_muted="#64d413", log_bg="#808080", log_fg="#000000", flat_cards=True),
    "matrix": Palette(  # black and green terminal
        label="Matrix", bg="#000000", surface="#000000", border="#0f5f1f", text="#00ff41",
        muted="#00b32c", accent="#003b0f", accent_hover="#00591a", accent_pressed="#007a22",
        accent_text="#00ff41", select="#00ff41", select_text="#000000", secondary="#001a07",
        secondary_hover="#003b0f", secondary_text="#00ff41", disabled_bg="#000000",
        disabled_fg="#0a4d18", header_bg="#000000", header_fg="#00ff41", header_muted="#00b32c",
        log_bg="#000000", log_fg="#00ff41", mono_ui=True,
        status={"green": "#00ff41", "magenta": "#ff4fd8", "red": "#ff3b3b", "blue": "#3bc9ff",
                "black": "#00ff41"}),
}
"""Theme name -> :class:`Palette`."""

DEFAULT = "normal"


def palette(name: str) -> Palette:
    """The :class:`Palette` of theme ``name`` (a key of :data:`THEMES`).

    Raises
    ------
    ValueError
        Unknown theme.
    """
    try:
        return THEMES[name]
    except KeyError:
        raise ValueError(f"unknown theme {name!r}; use one of {', '.join(THEMES)}") from None


def _family(candidates: tuple[str, ...], fallback: str) -> str:
    try:
        available = set(tkfont.families())
    except tk.TclError:  # pragma: no cover - no display
        return fallback
    return next((f for f in candidates if f in available), fallback)


def fonts(root: tk.Misc, pal: Palette) -> dict[str, tuple]:
    """Fonts of the window: ``body``, ``small``, ``bold``, ``title``, ``section``, ``mono``."""
    mono = _family(("Cascadia Mono", "Consolas", "SF Mono", "Menlo", "DejaVu Sans Mono"),
                   tkfont.nametofont("TkFixedFont", root=root).actual("family"))
    ui = mono if pal.mono_ui else _family(
        ("Segoe UI", "SF Pro Text", "Helvetica Neue", "Cantarell", "DejaVu Sans"),
        tkfont.nametofont("TkDefaultFont", root=root).actual("family"))
    return {
        "body": (ui, 10),
        "small": (ui, 9),
        "bold": (ui, 10, "bold"),
        "title": (ui, 12, "bold"),
        "section": (ui, 8, "bold"),
        "mono": (mono, 9, "bold") if pal.label.startswith("Old") else (mono, 9),
    }


def enable_high_dpi() -> None:
    """Sharp text on scaled Windows displays; call before the first ``tk.Tk()``.

    Nothing happens on other platforms or when the process already chose a DPI mode.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):  # pragma: no cover - older Windows
        pass


def apply(root: tk.Misc, pal: Palette) -> dict[str, tuple]:
    """Define the ``K.*`` ttk styles for ``pal`` on the ``clam`` theme; return :func:`fonts`.

    The ttk theme is per Tcl interpreter: other ttk widgets of the same application (RoiQuest
    opened from kalliope) also switch to ``clam``.
    """
    p = pal
    f = fonts(root, p)
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure(".", background=p.bg, foreground=p.text, font=f["body"], bordercolor=p.border,
                 lightcolor=p.bg, darkcolor=p.bg, troughcolor=p.bg, focuscolor=p.accent,
                 selectbackground=p.select, selectforeground=p.select_text)

    # frames and labels
    card_border = p.surface if p.flat_cards else p.border
    st.configure("K.TFrame", background=p.bg)
    st.configure("K.Card.TFrame", background=p.surface, relief="solid", borderwidth=1,
                 bordercolor=card_border, lightcolor=card_border, darkcolor=card_border)
    st.configure("K.CardInner.TFrame", background=p.surface, borderwidth=0)
    st.configure("K.Header.TFrame", background=p.header_bg)
    st.configure("K.Status.TFrame", background=p.bg)
    st.configure("K.Section.TLabel", background=p.surface, foreground=p.muted, font=f["section"])
    st.configure("K.Notice.TLabel", background=p.surface, foreground=p.text, font=f["body"])
    st.configure("K.Status.TLabel", background=p.bg, foreground=p.muted, font=f["small"])
    st.configure("K.Header.TLabel", background=p.header_bg, foreground=p.header_fg, font=f["title"])
    st.configure("K.HeaderMuted.TLabel", background=p.header_bg, foreground=p.header_muted,
                 font=f["small"])
    st.configure("K.Field.TLabel", background=p.bg, foreground=p.muted, font=f["section"])
    st.configure("K.TSeparator", background=p.border)

    # buttons: primary and secondary, flat, with hover and pressed states
    for name, bg, hover, pressed, fg in (
        ("K.Primary.TButton", p.accent, p.accent_hover, p.accent_pressed, p.accent_text),
        ("K.TButton", p.secondary, p.secondary_hover, p.accent_pressed if p.mono_ui else p.border,
         p.secondary_text),
    ):
        edge = p.border if p.mono_ui else bg
        st.configure(name, background=bg, foreground=fg, borderwidth=1 if p.mono_ui else 0,
                     focusthickness=0, relief="flat", padding=(12, 5), anchor="center",
                     lightcolor=edge, darkcolor=edge, bordercolor=edge, font=f["body"])
        st.map(name,
               background=[("disabled", p.disabled_bg), ("pressed", pressed), ("active", hover)],
               foreground=[("disabled", p.disabled_fg)],
               lightcolor=[("disabled", p.disabled_bg if not p.mono_ui else p.border),
                           ("pressed", pressed), ("active", hover)],
               darkcolor=[("disabled", p.disabled_bg if not p.mono_ui else p.border),
                          ("pressed", pressed), ("active", hover)],
               bordercolor=[("disabled", p.disabled_bg if not p.mono_ui else p.border),
                            ("pressed", pressed), ("active", hover)])

    # check boxes on each background
    for parent, fg, name in ((p.surface, p.text, "K.Card.TCheckbutton"),
                             (p.header_bg, p.header_fg, "K.Header.TCheckbutton")):
        st.configure(name, background=parent, foreground=fg, indicatorbackground=p.surface,
                     indicatorforeground=p.accent_text, indicatorrelief="flat",
                     indicatormargin=(0, 0, 6, 0), padding=(0, 2), focusthickness=0,
                     upperbordercolor=p.border, lowerbordercolor=p.border)
        st.map(name, background=[("active", parent)], foreground=[("active", fg)],
               indicatorbackground=[("selected", p.accent if not p.mono_ui else p.text),
                                    ("active", p.secondary_hover)],
               indicatorforeground=[("selected", p.accent_text if not p.mono_ui else p.bg)])

    # drop-downs (the popdown lists are restyled by restyle_combobox)
    st.configure("TCombobox", fieldbackground=p.surface, background=p.surface, foreground=p.text,
                 arrowcolor=p.muted, bordercolor=p.border, lightcolor=p.surface,
                 darkcolor=p.surface, padding=(6, 3), arrowsize=13, insertcolor=p.text)
    st.map("TCombobox",
           fieldbackground=[("readonly", p.surface), ("disabled", p.disabled_bg)],
           background=[("readonly", p.surface), ("active", p.surface)],
           foreground=[("disabled", p.disabled_fg), ("readonly", p.text)],
           selectbackground=[("readonly", p.surface)], selectforeground=[("readonly", p.text)],
           bordercolor=[("focus", p.accent if not p.mono_ui else p.text), ("hover", p.muted)],
           lightcolor=[("focus", p.surface)], darkcolor=[("focus", p.surface)],
           arrowcolor=[("hover", p.text)])
    st.configure("K.TEntry", fieldbackground=p.surface, foreground=p.text, bordercolor=p.border,
                 lightcolor=p.surface, darkcolor=p.surface, padding=(6, 3), insertcolor=p.text)
    st.map("K.TEntry", bordercolor=[("focus", p.accent if not p.mono_ui else p.text), ("hover", p.muted)],
           lightcolor=[("focus", p.surface)], darkcolor=[("focus", p.surface)])
    for key, value in (("background", p.surface), ("foreground", p.text),
                       ("selectBackground", p.select), ("selectForeground", p.select_text),
                       ("font", f["body"]), ("relief", "flat"), ("borderWidth", 0)):
        root.option_add(f"*TCombobox*Listbox.{key}", value)

    # thin scroll bars without arrows (shown only when needed, see AutoScrollbar)
    for orient in ("Vertical", "Horizontal"):
        name = f"K.{orient}.TScrollbar"
        st.layout(name, [(f"{orient}.Scrollbar.trough", {"sticky": "nsew", "children": [
            (f"{orient}.Scrollbar.thumb", {"expand": 1, "sticky": "nsew"})]})])
        st.configure(name, background=p.secondary_hover, troughcolor=p.surface,
                     bordercolor=p.surface, lightcolor=p.secondary_hover,
                     darkcolor=p.secondary_hover, relief="flat", gripcount=0, arrowsize=8)
        st.map(name, background=[("active", p.muted)], lightcolor=[("active", p.muted)],
               darkcolor=[("active", p.muted)])
    # tabs: the selected one looks like the cards; one that cannot be used is gray
    st.configure("K.TNotebook", background=p.bg, borderwidth=0, tabmargins=(0, 0, 0, 0),
                 lightcolor=p.bg, darkcolor=p.bg, bordercolor=p.bg)
    st.configure("K.TNotebook.Tab", background=p.bg, foreground=p.muted, padding=(14, 5), font=f["body"],
                 borderwidth=1, lightcolor=p.bg, darkcolor=p.bg, bordercolor=p.bg)
    st.map("K.TNotebook.Tab",
           background=[("selected", p.surface), ("disabled", p.bg), ("active", p.secondary_hover)],
           foreground=[("disabled", p.disabled_fg), ("selected", p.text)],
           lightcolor=[("selected", p.surface)], bordercolor=[("selected", p.border)],
           padding=[("selected", (14, 5))], expand=[("selected", (0, 0, 0, 0))])
    st.configure("K.TPanedwindow", background=p.bg)
    st.configure("Sash", sashthickness=PAD, gripcount=0, background=p.bg, lightcolor=p.bg,
                 darkcolor=p.bg, bordercolor=p.bg)
    st.configure("K.Horizontal.TProgressbar", background=p.accent if not p.mono_ui else p.text,
                 troughcolor=p.secondary, bordercolor=p.secondary,
                 lightcolor=p.accent if not p.mono_ui else p.text,
                 darkcolor=p.accent if not p.mono_ui else p.text, thickness=3)
    return f


def style_listbox(lb: tk.Listbox, f: dict[str, tuple], pal: Palette) -> None:
    """Flat colours for a tk ``Listbox`` (ttk has no list widget with per-item colours).

    In the old-school theme lists stay white with black text, as in MATLAB.
    """
    bg, fg = ("#ffffff", "#000000") if pal.flat_cards else (pal.surface, pal.text)
    lb.configure(background=bg, foreground=fg, font=f["body"], relief="flat", borderwidth=0,
                 highlightthickness=0, selectbackground=pal.select, selectforeground=pal.select_text,
                 activestyle="none", selectborderwidth=0)


def style_text(text: tk.Text, f: dict[str, tuple], pal: Palette) -> None:
    """Flat colours for the log ``Text``."""
    text.configure(background=pal.log_bg, foreground=pal.log_fg, font=f["mono"], relief="flat",
                   borderwidth=0, highlightthickness=0, padx=8, pady=6, insertbackground=pal.log_fg,
                   selectbackground=pal.select, selectforeground=pal.select_text)


def restyle_combobox(cb: ttk.Combobox, f: dict[str, tuple], pal: Palette) -> None:
    """Colours of an existing drop-down list (``option_add`` reaches only new ones)."""
    try:
        popdown = cb.tk.call("ttk::combobox::PopdownWindow", cb)
        cb.tk.call(f"{popdown}.f.l", "configure", "-background", pal.surface, "-foreground", pal.text,
                   "-selectbackground", pal.select, "-selectforeground", pal.select_text,
                   "-font", f["body"])
    except tk.TclError:  # pragma: no cover - Tk without the ttk popdown helper
        pass


def status_colour(pal: Palette, key: str) -> str:
    """Colour of an ExpIDs list status (key of :data:`COLOURS`) in this theme."""
    if pal.flat_cards:  # white lists: MATLAB's colours
        return COLOURS.get(key, COLOURS["black"])
    return pal.status.get(key, pal.status.get("black", pal.text))


class AutoScrollbar(ttk.Scrollbar):
    """A grid-managed scroll bar that hides itself while everything is visible."""

    def set(self, first, last):
        if float(first) <= 0.0 and float(last) >= 1.0:
            self.grid_remove()
        else:
            self.grid()
        super().set(first, last)
