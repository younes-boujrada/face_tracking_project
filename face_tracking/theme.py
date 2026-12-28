"""Thème visuel commun (couleurs, polices et styles ttk) des interfaces Tkinter.

Le design reprend exactement la palette sombre et l'accent ambre de
l'interface de suivi existante, afin que les quatre espaces (Enregistrement,
Reconnaissance, Gestion des personnes, Suivi) soient cohérents.
"""
from __future__ import annotations

import sys
import tkinter as tk
from tkinter import ttk

BG = "#12161b"
PANEL = "#1a1f26"
FIELD = "#232a33"
FG = "#e7ecf3"
MUTED = "#93a0b1"
ACCENT = "#f0b429"
ERROR = "#f87171"
SUCCESS = "#34d399"
WARN = "#fbbf24"
BORDER = "#2a323c"
VIDEO_BG = "#0a0d11"


def _platform_fonts() -> tuple[str, str]:
    """Polices disponibles sur le système (Tk applique un repli si absentes)."""
    if sys.platform.startswith("win"):
        return "Segoe UI", "Consolas"
    if sys.platform == "darwin":
        return "Helvetica Neue", "Menlo"
    return "DejaVu Sans", "DejaVu Sans Mono"


UI_FONT, MONO_FONT = _platform_fonts()


def apply_theme(root: tk.Misc) -> None:
    """Configure les styles ttk et les options globales sur la fenêtre racine."""
    root.configure(bg=BG)
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure(".", background=BG, foreground=FG, fieldbackground=FIELD,
                    bordercolor=FIELD, lightcolor=BG, darkcolor=BG, font=(UI_FONT, 9))
    style.configure("TFrame", background=BG)
    style.configure("Panel.TFrame", background=PANEL)
    style.configure("TLabel", background=BG, foreground=FG)
    style.configure("Panel.TLabel", background=PANEL, foreground=FG)
    style.configure("Title.TLabel", background=BG, foreground=FG, font=(UI_FONT, 16, "bold"))
    style.configure("Sub.TLabel", background=BG, foreground=MUTED, font=(UI_FONT, 9))
    style.configure("Section.TLabel", background=PANEL, foreground=ACCENT,
                    font=(UI_FONT, 10, "bold"))
    style.configure("Value.TLabel", background=PANEL, foreground=MUTED, font=(MONO_FONT, 9))
    style.configure("Counter.TLabel", background=BG, foreground=FG, font=(MONO_FONT, 11))
    style.configure("Status.TLabel", background=BG, foreground=MUTED, font=(UI_FONT, 9))
    style.configure("Error.Status.TLabel", background=BG, foreground=ERROR, font=(UI_FONT, 9))
    style.configure("Success.Status.TLabel", background=BG, foreground=SUCCESS, font=(UI_FONT, 9))
    style.configure("Warning.Status.TLabel", background=BG, foreground=WARN, font=(UI_FONT, 9))
    style.configure("PanelTitle.TLabel", background=PANEL, foreground=FG, font=(UI_FONT, 14, "bold"))
    style.configure("PanelSuccessTitle.TLabel", background=PANEL, foreground=SUCCESS,
                    font=(UI_FONT, 14, "bold"))
    style.configure("PanelErrorTitle.TLabel", background=PANEL, foreground=ERROR,
                    font=(UI_FONT, 14, "bold"))
    style.configure("PanelWarningTitle.TLabel", background=PANEL, foreground=WARN,
                    font=(UI_FONT, 13, "bold"))
    style.configure("PanelMutedTitle.TLabel", background=PANEL, foreground=MUTED,
                    font=(UI_FONT, 13, "bold"))
    style.configure("PanelStatus.TLabel", background=PANEL, foreground=MUTED, font=(UI_FONT, 9))
    style.configure("PanelError.TLabel", background=PANEL, foreground=ERROR, font=(UI_FONT, 9))
    style.configure("PanelSuccess.TLabel", background=PANEL, foreground=SUCCESS,
                    font=(UI_FONT, 9, "bold"))
    style.configure("PanelWarning.TLabel", background=PANEL, foreground=WARN, font=(UI_FONT, 9))
    style.configure("CardTitle.TLabel", background=PANEL, foreground=FG, font=(UI_FONT, 11, "bold"))
    style.configure("CardStrong.TLabel", background=PANEL, foreground=FG, font=(UI_FONT, 10, "bold"))
    style.configure("CardText.TLabel", background=PANEL, foreground=MUTED, font=(UI_FONT, 9))
    style.configure("CardAccent.TLabel", background=PANEL, foreground=ACCENT,
                    font=(MONO_FONT, 10, "bold"))
    style.configure("FieldLabel.TLabel", background=PANEL, foreground=MUTED, font=(UI_FONT, 8, "bold"))
    style.configure("SidebarTitle.TLabel", background=PANEL, foreground=ACCENT,
                    font=(UI_FONT, 11, "bold"))
    style.configure("SidebarMuted.TLabel", background=PANEL, foreground=MUTED, font=(UI_FONT, 8))
    style.configure("SidebarCount.TLabel", background=PANEL, foreground=FG, font=(UI_FONT, 10, "bold"))
    style.configure("SidebarError.TLabel", background=PANEL, foreground=ERROR, font=(UI_FONT, 8))
    style.configure("SidebarOk.TLabel", background=PANEL, foreground=SUCCESS, font=(UI_FONT, 8))

    style.configure("TButton", background=FIELD, foreground=FG, padding=(10, 6),
                    borderwidth=0, focusthickness=0, font=(UI_FONT, 9))
    style.map("TButton", background=[("active", "#2c3542"), ("disabled", "#1b2027")],
              foreground=[("disabled", "#5b6675")])
    style.configure("Small.TButton", background=FIELD, foreground=FG, padding=(7, 3),
                    borderwidth=0, focusthickness=0, font=(UI_FONT, 8))
    style.map("Small.TButton", background=[("active", "#2c3542"), ("disabled", "#1b2027")],
              foreground=[("disabled", "#5b6675")])
    style.configure("SmallDanger.TButton", background="#3a2626", foreground=ERROR, padding=(7, 3),
                    borderwidth=0, focusthickness=0, font=(UI_FONT, 8))
    style.map("SmallDanger.TButton", background=[("active", "#4d2f2f"), ("disabled", "#241c1c")],
              foreground=[("disabled", "#6b5555")])
    style.configure("Accent.TButton", background=ACCENT, foreground="#16202b",
                    font=(UI_FONT, 10, "bold"), padding=(12, 7))
    style.map("Accent.TButton", background=[("active", "#ffc94d"), ("disabled", "#5d5026")],
              foreground=[("disabled", "#8a7b55")])
    style.configure("Stop.TButton", background="#3a2626", foreground=ERROR)
    style.map("Stop.TButton", background=[("active", "#4d2f2f")])
    style.configure("Danger.TButton", background="#3a2626", foreground=ERROR,
                    font=(UI_FONT, 10, "bold"), padding=(12, 7))
    style.map("Danger.TButton", background=[("active", "#4d2f2f"), ("disabled", "#241c1c")],
              foreground=[("disabled", "#6b5555")])
    style.configure("Success.TButton", background="#1f3a2e", foreground=SUCCESS,
                    font=(UI_FONT, 10, "bold"), padding=(12, 7))
    style.map("Success.TButton", background=[("active", "#264a3a"), ("disabled", "#1c2a24")],
              foreground=[("disabled", "#557066")])
    style.configure("Nav.TButton", background=PANEL, foreground=MUTED, anchor="w",
                    padding=(16, 12), borderwidth=0, focusthickness=0, font=(UI_FONT, 10))
    style.map("Nav.TButton", background=[("active", "#20262f")], foreground=[("active", FG)])
    style.configure("NavActive.TButton", background=FIELD, foreground=ACCENT, anchor="w",
                    padding=(16, 12), borderwidth=0, focusthickness=0, font=(UI_FONT, 10, "bold"))
    style.map("NavActive.TButton", background=[("active", FIELD)], foreground=[("active", ACCENT)])

    style.configure("TCheckbutton", background=PANEL, foreground=FG)
    style.map("TCheckbutton", background=[("active", PANEL)], foreground=[("disabled", MUTED)])
    style.configure("TCombobox", foreground=FG, fieldbackground=FIELD, background=FIELD,
                    arrowcolor=FG)
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", FIELD), ("disabled", FIELD)],
        foreground=[("readonly", FG), ("disabled", MUTED)],
        background=[("readonly", FIELD), ("active", "#2c3542")],
        selectbackground=[("readonly", FIELD)],
        selectforeground=[("readonly", FG)],
    )
    root.option_add("*TCombobox*Listbox.background", FIELD)
    root.option_add("*TCombobox*Listbox.foreground", FG)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", "#16202b")

    style.configure("TEntry", fieldbackground=FIELD, foreground=FG, insertcolor=FG,
                    bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, padding=(8, 6))
    style.map(
        "TEntry",
        fieldbackground=[("disabled", PANEL), ("readonly", PANEL)],
        foreground=[("disabled", MUTED)],
        bordercolor=[("focus", ACCENT)],
    )

    style.configure("TScale", background=PANEL, troughcolor=FIELD)
    style.configure("TSeparator", background=BORDER)
    style.configure("Confidence.Horizontal.TProgressbar", troughcolor=FIELD, background=ACCENT,
                    bordercolor=FIELD, lightcolor=ACCENT, darkcolor=ACCENT, thickness=10)
    style.configure("TScrollbar", background=FIELD, troughcolor=PANEL, bordercolor=PANEL,
                    arrowcolor=FG, lightcolor=FIELD, darkcolor=FIELD)
    style.map("TScrollbar", background=[("active", "#2c3542")])
