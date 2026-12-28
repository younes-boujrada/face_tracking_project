"""Petits composants Tkinter réutilisables (images, conteneur défilant)."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from .theme import BG, PANEL


def bgr_to_photo(image: np.ndarray | None, max_width: int, max_height: int,
                 master: tk.Misc | None = None) -> tk.PhotoImage | None:
    """Convertit une image OpenCV (BGR) en PhotoImage Tkinter (format PPM)."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return None
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        return None
    ratio = min(max_width / width, max_height / height)
    new_width = max(1, int(round(width * ratio)))
    new_height = max(1, int(round(height * ratio)))
    if ratio < 1.0:
        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    else:
        resized = image
    try:
        ok, buffer = cv2.imencode(".ppm", resized)
    except cv2.error:
        return None
    if not ok:
        return None
    try:
        return tk.PhotoImage(master=master, data=buffer.tobytes())
    except tk.TclError:
        return None


class ScrollableFrame(ttk.Frame):
    """Zone défilante verticale contenant `self.inner` (un ttk.Frame)."""

    def __init__(self, master: tk.Misc, *, background: str = BG, **kwargs: object) -> None:
        super().__init__(master, **kwargs)  # type: ignore[arg-type]
        self.canvas = tk.Canvas(self, bg=background, highlightthickness=0, bd=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.inner = ttk.Frame(self.canvas, style="TFrame")
        self._window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)

    def _on_inner_configure(self, _event: object) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.canvas.itemconfigure(self._window, width=event.width)

    def _bind_wheel(self, _event: object) -> None:
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)
        self.canvas.bind_all("<Button-4>", self._on_wheel)
        self.canvas.bind_all("<Button-5>", self._on_wheel)

    def _unbind_wheel(self, _event: object) -> None:
        self.canvas.unbind_all("<MouseWheel>")
        self.canvas.unbind_all("<Button-4>")
        self.canvas.unbind_all("<Button-5>")

    def _on_wheel(self, event: tk.Event) -> None:
        if getattr(event, "num", None) == 4:
            delta = -1
        elif getattr(event, "num", None) == 5:
            delta = 1
        else:
            delta = -1 if event.delta > 0 else 1
        self.canvas.yview_scroll(delta, "units")

    def scroll_to_top(self) -> None:
        self.canvas.yview_moveto(0.0)

    def clear(self) -> None:
        for child in self.inner.winfo_children():
            child.destroy()


class Card(tk.Frame):
    """Cadre sombre arrondi visuellement (simple bordure de 1 px)."""

    def __init__(self, master: tk.Misc, *, padding: int = 14, **kwargs: object) -> None:
        super().__init__(master, bg=PANEL, highlightthickness=1,
                         highlightbackground="#252c36", highlightcolor="#252c36", bd=0, **kwargs)  # type: ignore[arg-type]
        self.body = ttk.Frame(self, style="Panel.TFrame", padding=padding)
        self.body.pack(fill="both", expand=True)


def field_label(master: tk.Misc, text: str, row: int, column: int, **grid: object) -> ttk.Label:
    label = ttk.Label(master, text=text, style="FieldLabel.TLabel")
    label.grid(row=row, column=column, sticky="w", padx=(0, 10), pady=(6, 2), **grid)  # type: ignore[arg-type]
    return label
