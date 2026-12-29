"""Apply the lab style to an application. Call apply_style(app) once at start."""

import tempfile
from pathlib import Path
from string import Template

from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPalette, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

from .tokens import COLOR, FONT, PLOT_LINES, SIZE

FOLDER = Path(__file__).parent
_icon_folder = None  # temporary folder for the coloured icons used by the style sheet


def apply_style(app: QApplication) -> None:
    """Load the fonts, set the palette and set the style sheet for the whole application."""
    app.setStyle("Fusion")  # same base look on every Windows version

    for font_file in sorted((FOLDER / "fonts").glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(font_file))
    font = QFont(FONT["text"])
    font.setPixelSize(SIZE["font"])
    app.setFont(font)

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(COLOR["window"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(COLOR["text"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(COLOR["control"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(COLOR["text"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(COLOR["control"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(COLOR["text"]))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(COLOR["accent"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(COLOR["on_accent"]))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(COLOR["text_disabled"]))
    app.setPalette(palette)

    values = dict(COLOR)
    values.update(SIZE)
    values["font_text"] = FONT["text"]
    values["font_numbers"] = FONT["numbers"]
    # Qt adds the 1 px border on each side to min-height
    values["control_inner"] = SIZE["control_height"] - 2
    values["icon_caret_down"] = _colored_icon_file("caret-down", "text_secondary")
    values["icon_check"] = _colored_icon_file("check", "on_accent")

    template = Template((FOLDER / "style.qss").read_text(encoding="utf-8"))
    app.setStyleSheet(template.substitute(values))


def set_kind(widget: QWidget, kind: str) -> None:
    """Give a widget a role, for example set_kind(button, "primary").

    Roles for buttons: "primary", "danger", "quiet".
    Roles for labels: "secondary", "numbers".
    """
    widget.setProperty("kind", kind)
    refresh(widget)


def set_state(widget: QWidget, state: str) -> None:
    """Mark an input as "error", or clear the mark with an empty text."""
    widget.setProperty("state", state)
    refresh(widget)


def refresh(widget: QWidget) -> None:
    """Make Qt read the style again after a property changed."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def icon(name: str, color_role: str = "text") -> QIcon:
    """Return a Phosphor icon from labstyle/icons in the colour of a role."""
    pixmap = QPixmap()
    pixmap.loadFromData(_colored_svg(name, color_role), "SVG")
    return QIcon(pixmap)


def apply_plot_style() -> None:
    """Set the pyqtgraph colours. Call it before any plot is created."""
    import pyqtgraph

    pyqtgraph.setConfigOption("background", COLOR["image_background"])
    pyqtgraph.setConfigOption("foreground", COLOR["text_secondary"])
    pyqtgraph.setConfigOption("antialias", True)


def plot_pen(index: int):
    """Return the pen for the plot line number index (0, 1, 2, ...)."""
    import pyqtgraph

    return pyqtgraph.mkPen(PLOT_LINES[index % len(PLOT_LINES)], width=1.5)


def _colored_svg(name: str, color_role: str) -> bytes:
    svg = (FOLDER / "icons" / f"{name}.svg").read_text(encoding="utf-8")
    return svg.replace("currentColor", COLOR[color_role]).encode("utf-8")


def _colored_icon_file(name: str, color_role: str) -> str:
    """Write a coloured copy of an icon to a temporary folder and return its path.

    The style sheet can only use icons from files, so the two icons it needs
    (combo box arrow and check mark) are written once at start.
    """
    global _icon_folder
    if _icon_folder is None:
        _icon_folder = tempfile.TemporaryDirectory(prefix="labstyle_")
    path = Path(_icon_folder.name) / f"{name}_{color_role}.svg"
    path.write_bytes(_colored_svg(name, color_role))
    return path.as_posix()  # Qt style sheets need forward slashes, also on Windows
