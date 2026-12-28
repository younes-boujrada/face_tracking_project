"""Espace « Gestion des personnes » : liste, recherche, modification, suppression.

Chaque personne est présentée sous forme de carte avec sa photo de référence,
ses informations et trois actions : Modifier, Photo (remplacement via caméra)
et Supprimer. La suppression efface la fiche, le descripteur facial, la photo
locale et les validations associées.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from .capture_dialog import CapturePhotoDialog
from .config import RecognitionConfig
from .database import (
    DatabaseError,
    DuplicateCinError,
    DuplicateFaceError,
    Person,
    PersonDatabase,
)
from .theme import BORDER, BG, FIELD, FG, MUTED, PANEL, UI_FONT, VIDEO_BG
from .widgets import ScrollableFrame, bgr_to_photo

_EDIT_FIELDS = (
    ("nom", "Nom *"),
    ("prenom", "Prénom *"),
    ("cin", "CIN *"),
    ("telephone", "Téléphone"),
    ("fonction", "Fonction / Poste"),
    ("departement", "Département / Service"),
    ("email", "E-mail"),
    ("adresse", "Adresse"),
)


class PersonEditDialog(tk.Toplevel):
    """Boîte de dialogue de modification de la fiche d'état civil."""

    def __init__(self, master: tk.Misc, person: Person, db: PersonDatabase) -> None:
        super().__init__(master)
        self.person = person
        self.db = db
        self.saved = False
        self.title(f"Modifier — {person.nom_complet}")
        self.configure(bg=BG)
        self.transient(master.winfo_toplevel())
        self.resizable(False, False)
        self.error_var = tk.StringVar(value="")
        self.vars = {name: tk.StringVar(value=getattr(person, name) or "") for name, _label in _EDIT_FIELDS}

        frame = ttk.Frame(self, padding=(18, 14, 18, 12))
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Modifier la fiche", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            frame,
            text="La photo et les données faciales ne changent pas ici : utilisez « Photo » dans la liste.",
            style="Sub.TLabel",
        ).pack(anchor="w", pady=(0, 8))

        form = ttk.Frame(frame)
        form.pack(fill="x")
        form.grid_columnconfigure(0, weight=1, uniform="edit")
        form.grid_columnconfigure(1, weight=1, uniform="edit")
        for index, (name, label) in enumerate(_EDIT_FIELDS):
            row, column = divmod(index, 2)
            holder = ttk.Frame(form)
            holder.grid(row=row, column=column, sticky="ew", padx=(0, 8) if column == 0 else (8, 0), pady=(6, 0))
            ttk.Label(holder, text=label.upper(), style="FieldLabel.TLabel").pack(anchor="w")
            ttk.Entry(holder, textvariable=self.vars[name], width=26).pack(fill="x", pady=(3, 0))

        notes_holder = ttk.Frame(frame)
        notes_holder.pack(fill="x", pady=(10, 0))
        ttk.Label(notes_holder, text="AUTRES INFORMATIONS", style="FieldLabel.TLabel").pack(anchor="w")
        self.notes_text = tk.Text(
            notes_holder, height=3, bg=FIELD, fg=FG, insertbackground=FG, relief="flat",
            font=(UI_FONT, 9), wrap="word", padx=6, pady=4, highlightthickness=1,
            highlightbackground=BORDER, highlightcolor="#f0b429",
        )
        self.notes_text.pack(fill="x", pady=(3, 0))
        self.notes_text.insert("1.0", person.notes or "")

        self.error_label = ttk.Label(
            frame, textvariable=self.error_var, style="Error.Status.TLabel", wraplength=440, justify="left"
        )
        self.error_label.pack(anchor="w", pady=(8, 0))

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=(8, 0))
        ttk.Button(buttons, text="Annuler", command=self.destroy).pack(side="right")
        ttk.Button(buttons, text="Enregistrer les modifications", style="Accent.TButton",
                   command=self.save).pack(side="right", padx=(0, 8))

        self.update_idletasks()
        width = max(self.winfo_reqwidth(), 520)
        height = self.winfo_reqheight()
        root = master.winfo_toplevel()
        x = max(0, root.winfo_rootx() + (root.winfo_width() - width) // 2)
        y = max(0, root.winfo_rooty() + (root.winfo_height() - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.grab_set()
        self.bind("<Escape>", lambda _e: self.destroy())
        self.protocol("WM_DELETE_WINDOW", self.destroy)

    def save(self) -> None:
        notes = self.notes_text.get("1.0", "end-1c").strip()
        try:
            self.db.update_person_info(
                int(self.person.id),
                nom=self.vars["nom"].get(),
                prenom=self.vars["prenom"].get(),
                cin=self.vars["cin"].get(),
                fonction=self.vars["fonction"].get(),
                departement=self.vars["departement"].get(),
                telephone=self.vars["telephone"].get(),
                email=self.vars["email"].get(),
                adresse=self.vars["adresse"].get(),
                notes=notes,
            )
        except (DuplicateCinError, ValueError, DatabaseError) as error:
            self.error_var.set(str(error))
            messagebox.showerror("Modification impossible", str(error), parent=self)
            return
        except Exception as error:  # noqa: BLE001
            self.error_var.set(str(error))
            messagebox.showerror("Erreur", str(error), parent=self)
            return
        self.saved = True
        self.destroy()


class PeoplePage(ttk.Frame):
    """Liste des personnes enregistrées avec photos et actions de gestion."""

    def __init__(
        self,
        master: tk.Misc,
        db: PersonDatabase,
        config: RecognitionConfig | None = None,
        *,
        on_people_changed: object = None,
        on_add_person: object = None,
        set_status: object = None,
    ) -> None:
        super().__init__(master, style="TFrame", padding=(18, 12, 18, 8))
        self.db = db
        self.config = config or RecognitionConfig()
        self._on_people_changed = on_people_changed
        self._on_add_person = on_add_person
        self._set_global_status = set_status or (lambda *_a, **_k: None)
        self._photos: list[tk.PhotoImage] = []
        self.search_var = tk.StringVar(value="")
        self.count_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="")
        self._search_job: str | None = None

        self._build_layout()
        self.search_var.trace_add("write", self._on_search_changed)
        self.refresh()

    def _build_layout(self) -> None:
        ttk.Label(self, text="Gestion des personnes", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            self,
            text="Consultez, recherchez, modifiez ou supprimez les personnes enregistrées et leurs photos.",
            style="Sub.TLabel",
        ).pack(anchor="w")

        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", pady=(10, 8))
        ttk.Label(toolbar, text="Rechercher", style="Status.TLabel").pack(side="left", padx=(0, 6))
        self.search_entry = ttk.Entry(toolbar, textvariable=self.search_var, width=36)
        self.search_entry.pack(side="left")
        ttk.Button(toolbar, text="Actualiser", command=self.refresh).pack(side="left", padx=(8, 0))
        ttk.Label(toolbar, textvariable=self.count_var, style="Counter.TLabel").pack(side="right")

        self.scroll = ScrollableFrame(self, background=BG)
        self.scroll.pack(fill="both", expand=True)

        ttk.Label(self, textvariable=self.status_var, style="Status.TLabel").pack(anchor="w", pady=(6, 0))

    def _on_search_changed(self, *_args: object) -> None:
        if self._search_job is not None:
            try:
                self.after_cancel(self._search_job)
            except tk.TclError:
                pass
        self._search_job = self.after(150, self._run_search)

    def _run_search(self) -> None:
        self._search_job = None
        self.refresh()

    # -- affichage ------------------------------------------------------------
    def refresh(self) -> None:
        """Recharge la liste depuis la base (après ajout, modification ou suppression)."""
        self.scroll.clear()
        self._photos.clear()
        query = self.search_var.get().strip()
        people = self.db.search_people(query) if query else self.db.list_people()
        total = self.db.count()
        plural = "s" if total != 1 else ""
        self.count_var.set(f"{total} personne{plural} enregistrée{plural}")

        if not people:
            self._show_empty(query if total else "")
            return

        for person in people:
            self._add_card(person)

    def _show_empty(self, query: str) -> None:
        holder = ttk.Frame(self.scroll.inner, padding=(20, 40))
        holder.pack(fill="both", expand=True)
        if query:
            message = f"Aucune personne ne correspond à « {query} »."
            ttk.Label(holder, text=message, style="Sub.TLabel").pack(anchor="center")
            return
        ttk.Label(
            holder,
            text="Aucune personne enregistrée pour le moment.",
            style="Title.TLabel",
        ).pack(anchor="center")
        ttk.Label(
            holder,
            text="Utilisez l'espace « Enregistrement » pour capturer un visage et créer une première fiche.",
            style="Sub.TLabel",
        ).pack(anchor="center", pady=(6, 12))
        if callable(self._on_add_person):
            ttk.Button(holder, text="Aller à l'espace Enregistrement", style="Accent.TButton",
                       command=self._on_add_person).pack(anchor="center")

    def _add_card(self, person: Person) -> None:
        card = tk.Frame(
            self.scroll.inner, bg=PANEL, highlightthickness=1,
            highlightbackground="#252c36", highlightcolor="#252c36",
        )
        card.pack(fill="x", pady=(0, 8), padx=(0, 4))
        body = ttk.Frame(card, style="Panel.TFrame", padding=12)
        body.pack(fill="x")

        photo_box = tk.Frame(body, bg=VIDEO_BG, width=76, height=76, highlightthickness=1,
                             highlightbackground=BORDER)
        photo_box.pack(side="left")
        photo_box.pack_propagate(False)
        image = self.db.load_photo(person)
        photo = bgr_to_photo(image, 76, 76, self)
        photo_label = tk.Label(
            photo_box, bg=VIDEO_BG, fg=MUTED, text="Photo\nabsente", font=(UI_FONT, 8),
            justify="center",
        )
        photo_label.pack(fill="both", expand=True)
        if photo is not None:
            self._photos.append(photo)
            photo_label.configure(image=photo, text="")

        info = ttk.Frame(body, style="Panel.TFrame")
        info.pack(side="left", fill="x", expand=True, padx=(14, 10), anchor="w")
        ttk.Label(info, text=person.nom_complet, style="CardTitle.TLabel").pack(anchor="w")
        line_two = f"CIN : {person.cin}"
        if person.fonction:
            line_two += f"   ·   {person.fonction}"
        ttk.Label(info, text=line_two, style="CardStrong.TLabel", wraplength=520,
                  justify="left").pack(anchor="w", pady=(3, 0))
        details: list[str] = []
        if person.departement:
            details.append(f"Service : {person.departement}")
        if person.telephone:
            details.append(f"Tél. : {person.telephone}")
        if person.email:
            details.append(person.email)
        if not details:
            details.append("Aucune information complémentaire")
        ttk.Label(info, text="   ·   ".join(details), style="CardText.TLabel",
                  wraplength=520, justify="left").pack(anchor="w", pady=(2, 0))

        actions = ttk.Frame(body, style="Panel.TFrame")
        actions.pack(side="right", anchor="center")
        ttk.Button(actions, text="Modifier", style="Small.TButton",
                   command=lambda p=person: self._edit(p)).pack(side="left", padx=(0, 4))
        ttk.Button(actions, text="Photo", style="Small.TButton",
                   command=lambda p=person: self._replace_photo(p)).pack(side="left", padx=(0, 4))
        ttk.Button(actions, text="Supprimer", style="SmallDanger.TButton",
                   command=lambda p=person: self._delete(p)).pack(side="left")

    # -- actions --------------------------------------------------------------
    def _notify_changed(self) -> None:
        if callable(self._on_people_changed):
            self._on_people_changed()
        else:
            self.refresh()

    def _edit(self, person: Person) -> None:
        dialog = PersonEditDialog(self, person, self.db)
        self.wait_window(dialog)
        if dialog.saved:
            self._set_global_status(f"Fiche modifiée : {person.nom_complet}")
            self._notify_changed()

    def _replace_photo(self, person: Person) -> None:
        dialog = CapturePhotoDialog(self, self.config, person_name=person.nom_complet)
        self.wait_window(dialog)
        if dialog.result is None or person.id is None:
            return
        try:
            self.db.replace_photo(
                int(person.id), dialog.result.photo, dialog.result.embedding,
                duplicate_threshold=self.config.duplicate_threshold,
            )
        except DuplicateFaceError as error:
            messagebox.showerror("Doublon détecté", str(error))
            return
        except (ValueError, DatabaseError) as error:
            messagebox.showerror("Remplacement impossible", str(error))
            return
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("Erreur", str(error))
            return
        message = f"Photo remplacée pour {person.nom_complet}."
        self._set_global_status(message)
        self.status_var.set(message)
        self._notify_changed()
        messagebox.showinfo("Photo remplacée", message + "\nLe nouveau visage de référence est actif.")

    def _delete(self, person: Person) -> None:
        confirmed = messagebox.askyesno(
            "Supprimer la personne",
            f"Supprimer définitivement {person.nom_complet} (CIN {person.cin}) ?\n\n"
            "Sa photo, ses données faciales et ses validations seront également supprimées.\n"
            "Cette action est irréversible.",
        )
        if not confirmed or person.id is None:
            return
        try:
            self.db.delete_person(int(person.id))
        except DatabaseError as error:
            messagebox.showerror("Suppression impossible", str(error))
            return
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("Erreur", str(error))
            return
        message = f"Personne supprimée : {person.nom_complet} (photo et données faciales effacées)."
        self._set_global_status(message)
        self.status_var.set(message)
        self._notify_changed()

    # -- cycle de vie ---------------------------------------------------------
    def on_show(self) -> None:
        self.refresh()

    def on_hide(self) -> None:
        pass

    def shutdown(self) -> None:
        pass
