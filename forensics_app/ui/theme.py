"""Colours, fonts and widget styles shared by every window of the application."""

from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk


BACKGROUND = "#f5f7fa"
SURFACE = "#ffffff"
BORDER = "#d5dbe3"
HOVER = "#e6ecf3"
TEXT = "#1f2933"
MUTED = "#5f6c7b"
DISABLED = "#a3adb9"
ACCENT = "#3b6ea8"  # also the bar colour of the CLIP chart
ACCENT_HOVER = "#2f5b8d"
ON_ACCENT = "#ffffff"
CANVAS = "#20242b"
CANVAS_TEXT = "#c7ccd4"


def apply_theme(root: tk.Tk) -> None:
    """Style ttk widgets, plus the classic Tk ones used by menus and ``simpledialog``."""
    tkfont.nametofont("TkDefaultFont", root=root).configure(size=10)
    tkfont.nametofont("TkTextFont", root=root).configure(size=10)
    family = tkfont.nametofont("TkDefaultFont", root=root).actual("family")
    root.configure(background=BACKGROUND)
    _style_ttk(root, family)
    _style_classic_widgets(root)


def _style_ttk(root: tk.Tk, family: str) -> None:
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")

    style.configure(
        ".",
        background=BACKGROUND, foreground=TEXT, font="TkDefaultFont",
        bordercolor=BORDER, lightcolor=BACKGROUND, darkcolor=BACKGROUND,
        troughcolor=BACKGROUND, focuscolor=ACCENT,
        selectbackground=ACCENT, selectforeground=ON_ACCENT,
    )
    style.map(".", foreground=[("disabled", DISABLED)])

    # Labels
    style.configure("Title.TLabel", font=(family, 14, "bold"))
    style.configure("Section.TLabel", foreground=MUTED, font=(family, 9, "bold"))
    style.configure("Muted.TLabel", foreground=MUTED, font=(family, 9))
    style.configure("Prediction.TLabel", font=(family, 14, "bold"))
    style.configure("Status.TLabel", background=SURFACE, foreground=MUTED, padding=(12, 7))

    # Buttons: neutral by default, Accent for the main action, Tool and Lab for the sidebar
    _style_button(style, "TButton", SURFACE, HOVER, TEXT, BORDER, padding=(12, 6))
    _style_button(style, "Accent.TButton", ACCENT, ACCENT_HOVER, ON_ACCENT, ACCENT, padding=(12, 6))
    _style_button(style, "Tool.TButton", SURFACE, HOVER, TEXT, BORDER, padding=(10, 6), anchor="w")
    _style_button(style, "Lab.TButton", BACKGROUND, HOVER, TEXT, BORDER, padding=(2, 5), width=6)
    _style_button(style, "SelectedLab.TButton", ACCENT, ACCENT_HOVER, ON_ACCENT, ACCENT, padding=(2, 5), width=6)

    # Text fields, results table and divider lines
    style.configure("TEntry", fieldbackground=SURFACE, lightcolor=SURFACE, darkcolor=SURFACE, padding=5)
    style.map("TEntry", bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)])
    row_height = tkfont.nametofont("TkDefaultFont", root=root).metrics("linespace") + 10
    style.configure("Results.Treeview", background=SURFACE, fieldbackground=SURFACE, rowheight=row_height)
    style.map("Results.Treeview", background=[("selected", ACCENT)], foreground=[("selected", ON_ACCENT)])
    style.configure(
        "Results.Treeview.Heading",
        background=BACKGROUND, foreground=MUTED, font=(family, 9, "bold"), relief="flat", padding=(4, 6),
    )
    style.map("Results.Treeview.Heading", background=[("active", HOVER)])
    # Rows are never nested, so leave out the space reserved for the expand arrow
    style.layout("Results.Treeview.Item", [
        ("Treeitem.padding", {"sticky": "nswe", "children": [("Treeitem.text", {"sticky": "nswe"})]}),
    ])
    style.configure("Results.Treeview.Item", padding=(6, 0))
    style.configure("Line.TFrame", background=BORDER)
    style.configure("Sash", sashthickness=6, gripcount=0, background=BACKGROUND)


def _style_button(
    style: ttk.Style, name: str, background: str, hover: str, foreground: str, border: str, **options: object
) -> None:
    style.configure(
        name, background=background, foreground=foreground, bordercolor=border,
        lightcolor=background, darkcolor=background, relief="raised", **options,
    )
    states = [("disabled", BACKGROUND), ("pressed", hover), ("active", hover)]
    style.map(
        name, background=states, lightcolor=states, darkcolor=states,
        foreground=[("disabled", DISABLED)], bordercolor=[("focus", ACCENT)], relief=[("pressed", "raised")],
    )


def _style_classic_widgets(root: tk.Tk) -> None:
    options = {
        "*Toplevel.background": BACKGROUND,
        "*Frame.background": BACKGROUND,
        "*Label.background": BACKGROUND,
        "*Label.foreground": TEXT,
        "*Label.font": "TkDefaultFont",
        "*Button.background": SURFACE,
        "*Button.foreground": TEXT,
        "*Button.activeBackground": HOVER,
        "*Button.activeForeground": TEXT,
        "*Button.font": "TkDefaultFont",
        "*Button.relief": "flat",
        "*Button.highlightBackground": BORDER,
        "*Button.highlightColor": ACCENT,
        "*Button.highlightThickness": 1,
        "*Button.borderWidth": 0,
        "*Button.padX": 12,
        "*Button.padY": 5,
        "*Entry.background": SURFACE,
        "*Entry.foreground": TEXT,
        "*Entry.relief": "flat",
        "*Entry.borderWidth": 4,
        "*Entry.highlightBackground": BORDER,
        "*Entry.highlightColor": ACCENT,
        "*Entry.highlightThickness": 1,
        "*Entry.selectBackground": ACCENT,
        "*Entry.selectForeground": ON_ACCENT,
        "*Text.background": SURFACE,
        "*Text.foreground": TEXT,
        "*Text.relief": "flat",
        "*Text.highlightBackground": BORDER,
        "*Text.highlightColor": ACCENT,
        "*Text.highlightThickness": 1,
        "*Text.padX": 8,
        "*Text.padY": 8,
        "*Menu.background": SURFACE,
        "*Menu.foreground": TEXT,
        "*Menu.activeBackground": ACCENT,
        "*Menu.activeForeground": ON_ACCENT,
        "*Menu.font": "TkDefaultFont",
        "*Menu.relief": "flat",
        "*Menu.activeBorderWidth": 0,
    }
    for pattern, value in options.items():
        root.option_add(pattern, value)
