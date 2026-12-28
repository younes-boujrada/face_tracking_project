"""Fenêtre principale : navigation entre les quatre espaces de l'application.

Espaces disponibles :

* **Enregistrement** : capture caméra et création d'une fiche personne ;
* **Reconnaissance** : identification temps réel avec validation manuelle ;
* **Gestion des personnes** : liste, recherche, modification, suppression ;
* **Suivi** : détection et suivi multi-visages (fonctionnalité d'origine).

La base SQLite et les photos sont stockées localement dans `data/`. Au
changement d'espace, la caméra de la page quittée est arrêtée proprement.
"""
from __future__ import annotations

import sys
import tkinter as tk
import traceback
from tkinter import messagebox, ttk

from . import __version__
from .config import RecognitionConfig
from .database import PersonDatabase
from .enrollment_page import EnrollmentPage
from .gui import TrackingPage
from .people_page import PeoplePage
from .recognition import missing_models_message
from .recognition_page import RecognitionPage
from .theme import PANEL, apply_theme

_NAV_ITEMS = (
    ("enrollment", "Enregistrement"),
    ("recognition", "Reconnaissance"),
    ("people", "Gestion des personnes"),
    ("tracking", "Suivi"),
)


class FaceApp(tk.Tk):
    """Fenêtre principale du système local de reconnaissance faciale."""

    def __init__(
        self,
        initial_source: str = "0",
        auto_start: bool = False,
        *,
        db: PersonDatabase | None = None,
        config: RecognitionConfig | None = None,
    ) -> None:
        super().__init__()
        self.title(f"Reconnaissance faciale — Suivi et identification locale (v{__version__})")
        self.configure(bg=PANEL)
        apply_theme(self)
        self._center_on_screen(1320, 840)

        self.db = db or PersonDatabase()
        self.recognition_config = config or RecognitionConfig()
        self._current_key: str | None = None
        self.pages: dict[str, ttk.Frame] = {}
        self._nav_buttons: dict[str, ttk.Button] = {}

        self.sidebar_count_var = tk.StringVar(value="")
        self.sidebar_models_var = tk.StringVar(value="Modèles : vérification…")
        self.status_var = tk.StringVar(value="Prêt.")

        self._build_layout()
        self._create_pages(initial_source)
        self._update_people_count()
        self._update_models_indicator()
        self.show_page("enrollment")

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.report_callback_exception = self._on_tk_error
        self.after(300, self._check_models)
        if auto_start:
            self.show_page("tracking")
            self.after(500, self.pages["tracking"].start)

    # -- fenêtre --------------------------------------------------------------
    def _center_on_screen(self, width: int, height: int) -> None:
        """Place la fenêtre au centre de l'écran, sans dépasser de la barre des tâches."""
        self.update_idletasks()
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        width = min(width, max(980, screen_w - 60))
        height = min(height, max(680, screen_h - 90))
        x = max(0, (screen_w - width) // 2)
        y = max(0, (screen_h - height) // 2 - 20)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(min(1000, width), min(680, height))

    def _build_layout(self) -> None:
        sidebar = tk.Frame(self, bg=PANEL, width=216)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        brand = ttk.Frame(sidebar, style="Panel.TFrame", padding=(16, 16, 16, 10))
        brand.pack(side="top", fill="x")
        ttk.Label(
            brand, text="RECONNAISSANCE\nFACIALE", style="SidebarTitle.TLabel", justify="left"
        ).pack(anchor="w")
        ttk.Label(brand, text="Système local — OpenCV", style="SidebarMuted.TLabel").pack(
            anchor="w", pady=(4, 0)
        )

        footer = ttk.Frame(sidebar, style="Panel.TFrame", padding=(16, 10, 16, 14))
        footer.pack(side="bottom", fill="x")
        ttk.Separator(footer).pack(fill="x", pady=(0, 8))
        ttk.Label(
            footer, textvariable=self.sidebar_count_var, style="SidebarCount.TLabel",
            wraplength=184, justify="left",
        ).pack(anchor="w")
        self.sidebar_models_label = ttk.Label(
            footer, textvariable=self.sidebar_models_var, style="SidebarMuted.TLabel",
            wraplength=184, justify="left",
        )
        self.sidebar_models_label.pack(anchor="w", pady=(4, 0))
        self.status_label = ttk.Label(
            footer, textvariable=self.status_var, style="SidebarMuted.TLabel",
            wraplength=184, justify="left",
        )
        self.status_label.pack(anchor="w", pady=(8, 0))
        ttk.Label(
            footer,
            text="Données stockées localement\n(aucun envoi vers Internet)",
            style="SidebarMuted.TLabel", justify="left",
        ).pack(anchor="w", pady=(10, 0))

        nav = ttk.Frame(sidebar, style="Panel.TFrame")
        nav.pack(side="top", fill="x", pady=(10, 0))
        for key, label in _NAV_ITEMS:
            button = ttk.Button(
                nav, text=label, style="Nav.TButton",
                command=lambda k=key: self.show_page(k),
            )
            button.pack(fill="x", pady=(0, 2))
            self._nav_buttons[key] = button

        ttk.Separator(self, orient="vertical").pack(side="left", fill="y")

        self.content = ttk.Frame(self, style="TFrame")
        self.content.pack(side="left", fill="both", expand=True)
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)

    def _create_pages(self, initial_source: str) -> None:
        self.pages["enrollment"] = EnrollmentPage(
            self.content,
            self.db,
            self.recognition_config,
            on_people_changed=self._on_people_changed,
            set_status=self.set_status,
        )
        self.pages["recognition"] = RecognitionPage(
            self.content,
            self.db,
            self.recognition_config,
            set_status=self.set_status,
        )
        self.pages["people"] = PeoplePage(
            self.content,
            self.db,
            self.recognition_config,
            on_people_changed=self._on_people_changed,
            on_add_person=lambda: self.show_page("enrollment"),
            set_status=self.set_status,
        )
        self.pages["tracking"] = TrackingPage(
            self.content,
            initial_source=initial_source,
            auto_start=False,
            set_status=self.set_status,
        )
        for page in self.pages.values():
            page.grid(row=0, column=0, sticky="nsew")

    # -- navigation -----------------------------------------------------------
    def show_page(self, key: str) -> None:
        if key not in self.pages or key == self._current_key:
            return
        if self._current_key is not None:
            try:
                self.pages[self._current_key].on_hide()
            except Exception:  # noqa: BLE001 - ne jamais bloquer la navigation
                traceback.print_exc()
        self._current_key = key
        page = self.pages[key]
        page.tkraise()
        page.on_show()
        for page_key, button in self._nav_buttons.items():
            button.configure(style="NavActive.TButton" if page_key == key else "Nav.TButton")

    def _on_people_changed(self) -> None:
        people = self.pages.get("people")
        if people is not None:
            people.refresh()
        self._update_people_count()

    def _update_people_count(self) -> None:
        try:
            total = self.db.count()
        except Exception:  # noqa: BLE001
            total = 0
        plural = "s" if total != 1 else ""
        self.sidebar_count_var.set(f"{total} personne{plural} enregistrée{plural}")

    # -- modèles et barre d'état ---------------------------------------------
    def _update_models_indicator(self) -> bool:
        missing = missing_models_message()
        if missing:
            self.sidebar_models_var.set("Modèles manquants — lancez python tools/fetch_models.py")
            self.sidebar_models_label.configure(style="SidebarError.TLabel")
            return False
        self.sidebar_models_var.set("Modèles prêts (YuNet + SFace)")
        self.sidebar_models_label.configure(style="SidebarOk.TLabel")
        return True

    def _check_models(self) -> None:
        if not self._update_models_indicator():
            self.set_status("Modèles manquants : lancez python tools/fetch_models.py", error=True)

    def set_status(self, message: str, error: bool = False) -> None:
        self.status_var.set(str(message))
        self.status_label.configure(style="SidebarError.TLabel" if error else "SidebarMuted.TLabel")

    # -- erreurs et fermeture ------------------------------------------------
    def _on_tk_error(self, exc_type, value, tb) -> None:
        traceback.print_exception(exc_type, value, tb, file=sys.stderr)
        self.set_status(f"Erreur interne : {value}", error=True)
        messagebox.showerror("Erreur interne", str(value), parent=self)

    def _on_close(self) -> None:
        for page in self.pages.values():
            try:
                page.shutdown()
            except Exception:  # noqa: BLE001 - toujours fermer la fenêtre
                traceback.print_exc()
        self.destroy()


def run_app(initial_source: str = "0", auto_start: bool = False) -> int:
    """Ouvre la fenêtre principale et lance la boucle Tkinter."""
    app = FaceApp(initial_source, auto_start=auto_start)
    app.mainloop()
    return 0


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else "0"
    raise SystemExit(run_app(source, auto_start=source != "0"))
