"""Design tokens: every colour, size and font of the lab GUI style.

This is the only file in a project where colour codes, font names and
sizes are written. GUI code never contains these values; it asks for a
role (see guidelines/03-styling.md and guidelines/04-colour-meaning.md).
"""

STYLE_VERSION = "2.0.0"

# Colours. The key is the role, not the look.
COLOR = {
    # Surfaces
    "window": "#161615",         # background of every window
    "panel": "#201F1E",          # body of a panel, top bar, status bar
    "control": "#2B2A28",        # inputs, normal buttons, panel title strips
    "border": "#42403D",         # lines around controls
    # Text
    "text": "#EAE9E6",           # normal text
    "text_secondary": "#ABA9A4", # field labels, units, less important text
    "text_disabled": "#6C6A66",
    "control_disabled": "#252423",
    # Accent: main action, focus, selection, progress. Never a status.
    "accent": "#7CC4DC",
    "accent_hover": "#9DD5E7",
    "accent_pressed": "#5FAAC4",
    "on_accent": "#06222C",      # text and icons on an accent fill
    # Status. Meaning is fixed, see guidelines/04-colour-meaning.md
    "ok": "#7BD88F",             # working as expected
    "warning": "#F0B429",        # works, needs attention soon
    "error": "#FF7A7A",          # error, data at risk, destructive action
    "on_error": "#2B0A07",       # text and icons on an error fill
    "idle": "#6C6A66",           # off, not connected yet, no information
    "active": "#7CC4DC",         # an activity is running (same as accent)
    # Image views always have a pure black background
    "image_background": "#000000",
}

# Sizes in pixels
SIZE = {
    "font": 13,            # base text
    "font_small": 12,      # field labels, status bar
    "font_title": 14,      # panel titles
    "control_height": 32,  # buttons, inputs, combo boxes
    "radius": 4,           # corners of controls and panels
    "radius_small": 2,     # corners of check boxes, slider tracks
    "padding": 12,         # inside panels and buttons
    "gap": 8,              # between controls and between panels
    "icon": 16,            # icons on buttons
}

# Fonts. The files are in labstyle/fonts.
FONT = {
    "text": "Source Sans 3",      # labels and text
    "numbers": "JetBrains Mono",  # every number, ID, path and log line
}

# Plot line colours (ColorBrewer Set2). They carry no meaning.
PLOT_LINES = ["#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854"]

# Image colour maps, by pyqtgraph name. Grey is the default because it
# does not change how bright a structure looks. Magma is the alternative.
IMAGE_COLORMAP_DEFAULT = "grey"
IMAGE_COLORMAP_ALTERNATIVE = "magma"
