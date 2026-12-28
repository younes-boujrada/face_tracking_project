"""Espace « Enregistrement » : caméra en direct, capture du visage et fiche.

Parcours : démarrer la caméra → cadrer un seul visage de face → capturer →
compléter la fiche → enregistrer (fiche + photo locale + descripteur SFace dans
la base SQLite).
"""
from __future__ import annotations

import queue
import tkinter as tk
from tkinter import messagebox, ttk

from .camera import CameraWorker
from .config import DetectorConfig, RecognitionConfig
from .database import (
    DatabaseError,
    DuplicateCinError,
    DuplicateFaceError,
    PersonDatabase,
    Person,
)
from .detectors import create_detector
from .enrollment import EnrollmentAnalysis, CapturedFace, analyze_enrollment_frame, capture_face
from .recognition import FaceEmbedder, missing_models_message
from .theme import BORDER, FIELD, FG, MUTED, UI_FONT, VIDEO_BG
from .widgets import bgr_to_photo

_FORM_FIELDS = (
    "nom", "prenom", "cin", "fonction", "departement", "telephone", "email", "adresse",
)


class EnrollmentPage(ttk.Frame):
    """Page d'enregistrement d'une nouvelle personne."""

    def __init__(
        self,
        master: tk.Misc,
        db: PersonDatabase,
        config: RecognitionConfig | None = None,
        *,
        on_people_changed: object = None,
        set_status: object = None,
    ) -> None:
        super().__init__(master, style="TFrame", padding=(18, 12, 18, 8))
        self.db = db
        self.config = config or RecognitionConfig()
        self._on_people_changed = on_people_changed
        self._set_global_status = set_status or (lambda *_a, **_k: None)

        self._worker: CameraWorker | None = None
        self._detector = None
        self._embedder: FaceEmbedder | None = None
        self._pending: CapturedFace | None = None
        self._photo_ref: tk.PhotoImage | None = None
        self._preview_photo: tk.PhotoImage | None = None
        self._live_analysis: EnrollmentAnalysis | None = None
        self._live_ok = False

        self.vars: dict[str, tk.StringVar] = {name: tk.StringVar() for name in _FORM_FIELDS}
        self.hint_var = tk.StringVar(value="Caméra désactivée.")
        self.capture_var = tk.StringVar(
            value="Aucune photo capturée. La caméra doit afficher un seul visage de face."
        )
        self.form_status_var = tk.StringVar(value="")

        self._build_layout()
        self.after(30, self._poll)

    # -- construction de l'interface -----------------------------------------
    def _build_layout(self) -> None:
        ttk.Label(self, text="Enregistrement d'une personne", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            self,
            text="Ouvrez la caméra, cadrez le visage, capturez la photo puis complétez la fiche.",
            style="Sub.TLabel",
        ).pack(anchor="w")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, pady=(10, 0))

        # Colonne gauche : aperçu caméra + commandes
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)

        video_box = tk.Frame(left, bg=VIDEO_BG, highlightthickness=1, highlightbackground="#252c36")
        video_box.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(video_box, bg=VIDEO_BG, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self._image_item = self.canvas.create_image(0, 0, anchor="center")
        self.placeholder = self.canvas.create_text(
            0, 0,
            text="Caméra désactivée\n\nCliquez sur « Démarrer la caméra », puis placez\nun seul visage de face devant l'objectif.",
            fill="#4d5866", font=(UI_FONT, 12), justify="center",
        )
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        controls = ttk.Frame(left)
        controls.pack(fill="x", pady=(8, 0))
        self.start_btn = ttk.Button(
            controls, text="Démarrer la caméra", style="Accent.TButton", command=self.start_camera
        )
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(
            controls, text="Arrêter", style="Stop.TButton", command=self.stop_camera, state="disabled"
        )
        self.stop_btn.pack(side="left", padx=(8, 0))
        self.capture_btn = ttk.Button(
            controls, text="Capturer le visage", style="Accent.TButton",
            command=self.capture, state="disabled",
        )
        self.capture_btn.pack(side="right")

        self.hint_label = ttk.Label(
            left, textvariable=self.hint_var, style="Status.TLabel", wraplength=640, justify="left"
        )
        self.hint_label.pack(anchor="w", pady=(8, 0))

        ttk.Frame(body, width=14).pack(side="left")

        # Colonne droite : fiche de la personne
        panel = ttk.Frame(body, style="Panel.TFrame", padding=14)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        panel.configure(width=470)

        ttk.Label(panel, text="FICHE DE LA PERSONNE", style="Section.TLabel").pack(anchor="w")

        photo_row = ttk.Frame(panel, style="Panel.TFrame")
        photo_row.pack(fill="x", pady=(8, 4))
        self.photo_box = tk.Frame(
            photo_row, bg=VIDEO_BG, width=120, height=120, highlightthickness=1, highlightbackground=BORDER
        )
        self.photo_box.pack(side="left")
        self.photo_box.pack_propagate(False)
        self.photo_label = tk.Label(
            self.photo_box, bg=VIDEO_BG, fg=MUTED, text="Aucune photo\ncapturée",
            font=(UI_FONT, 8), justify="center",
        )
        self.photo_label.pack(fill="both", expand=True)
        ttk.Label(
            photo_row, textvariable=self.capture_var, style="PanelStatus.TLabel",
            wraplength=280, justify="left",
        ).pack(side="left", padx=(12, 0), anchor="w")

        form = ttk.Frame(panel, style="Panel.TFrame")
        form.pack(fill="x", pady=(6, 0))
        form.grid_columnconfigure(0, weight=1, uniform="form")
        form.grid_columnconfigure(1, weight=1, uniform="form")

        self._add_field(form, "Nom *", self.vars["nom"], 0, 0)
        self._add_field(form, "Prénom *", self.vars["prenom"], 0, 1)
        self._add_field(form, "CIN *", self.vars["cin"], 1, 0)
        self._add_field(form, "Téléphone", self.vars["telephone"], 1, 1)
        self._add_field(form, "Fonction / Poste", self.vars["fonction"], 2, 0)
        self._add_field(form, "Département / Service", self.vars["departement"], 2, 1)
        self._add_field(form, "E-mail", self.vars["email"], 3, 0)
        self._add_field(form, "Adresse", self.vars["adresse"], 3, 1)

        notes_holder = ttk.Frame(form, style="Panel.TFrame")
        notes_holder.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Label(notes_holder, text="AUTRES INFORMATIONS", style="FieldLabel.TLabel").pack(anchor="w")
        self.notes_text = tk.Text(
            notes_holder, height=3, bg=FIELD, fg=FG, insertbackground=FG, relief="flat",
            font=(UI_FONT, 9), wrap="word", padx=6, pady=4, highlightthickness=1,
            highlightbackground=BORDER, highlightcolor="#f0b429",
        )
        self.notes_text.pack(fill="x", pady=(3, 0))

        buttons = ttk.Frame(panel, style="Panel.TFrame")
        buttons.pack(fill="x", pady=(12, 0))
        self.save_btn = ttk.Button(
            buttons, text="Enregistrer la personne", style="Accent.TButton",
            command=self.save, state="disabled",
        )
        self.save_btn.pack(side="left", fill="x", expand=True)
        ttk.Button(buttons, text="Effacer", command=self.clear_form).pack(side="left", padx=(8, 0))

        self.form_status_label = ttk.Label(
            panel, textvariable=self.form_status_var, style="PanelStatus.TLabel",
            wraplength=420, justify="left",
        )
        self.form_status_label.pack(anchor="w", pady=(10, 0))

    @staticmethod
    def _add_field(parent: ttk.Frame, label: str, variable: tk.StringVar,
                   row: int, column: int) -> None:
        holder = ttk.Frame(parent, style="Panel.TFrame")
        holder.grid(row=row, column=column, sticky="ew", padx=(0, 8) if column == 0 else (8, 0), pady=(6, 0))
        ttk.Label(holder, text=label.upper(), style="FieldLabel.TLabel").pack(anchor="w")
        ttk.Entry(holder, textvariable=variable).pack(fill="x", pady=(3, 0))

    # -- caméra ---------------------------------------------------------------
    def _ensure_detector(self):
        if self._detector is None:
            detector_config = DetectorConfig(
                kind="yunet", scale=1.0, max_side=1280, score_threshold=0.6, min_face_size=32
            )
            self._detector = create_detector("yunet", detector_config)
        return self._detector

    def _ensure_embedder(self) -> FaceEmbedder:
        if self._embedder is None:
            self._embedder = FaceEmbedder()
        return self._embedder

    def start_camera(self) -> None:
        if self._worker is not None and self._worker.is_running:
            return
        missing = missing_models_message()
        if missing:
            messagebox.showerror("Modèles manquants", missing)
            self._set_hint(missing, "error")
            return
        try:
            self._ensure_detector()
            self._ensure_embedder()
        except Exception as error:  # noqa: BLE001 - message clair à l'écran
            messagebox.showerror("Caméra", str(error))
            self._set_hint(str(error), "error")
            return

        worker = CameraWorker(str(self.config.camera_index), self._process_frame)
        worker.set_preview_size(max(self.canvas.winfo_width(), 480), max(self.canvas.winfo_height(), 320))
        self._worker = worker
        self._live_analysis = None
        self._live_ok = False
        worker.start()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.capture_btn.configure(state="disabled")
        self._set_hint("Ouverture de la caméra…", "normal")
        self._show_placeholder(False)

    def stop_camera(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.stop()
        self._live_analysis = None
        self._live_ok = False
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.capture_btn.configure(state="disabled")
        self._set_hint("Caméra arrêtée.", "normal")
        self._show_placeholder(True)
        self._preview_photo = None
        self.canvas.itemconfigure(self._image_item, image="")

    def _process_frame(self, frame, _index: int):
        analysis = analyze_enrollment_frame(frame, self._detector, self.config)
        return analysis.annotated, {"analysis": analysis}

    def _poll(self) -> None:
        worker = self._worker
        if worker is not None:
            try:
                while True:
                    payload = worker.frame_queue.get_nowait()
                    self._render_preview(payload[0])
            except queue.Empty:
                pass
            latest = worker.latest()
            if latest is not None:
                analysis = latest[1].get("analysis")
                if isinstance(analysis, EnrollmentAnalysis):
                    self._apply_analysis(analysis)
            try:
                while True:
                    kind, message = worker.message_queue.get_nowait()
                    if kind == "opened":
                        self._set_hint(f"Caméra active — {message}", "normal")
                        self._set_global_status(f"Enregistrement : caméra ouverte ({message})")
                    elif kind == "error":
                        self._camera_error(str(message))
                        break
            except queue.Empty:
                pass
        self.after(30, self._poll)

    def _camera_error(self, message: str) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.stop()
        self._live_analysis = None
        self._live_ok = False
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.capture_btn.configure(state="disabled")
        self._set_hint(message, "error")
        self._set_global_status(f"Erreur caméra : {message}", error=True)
        self._show_placeholder(True)
        self._preview_photo = None
        self.canvas.itemconfigure(self._image_item, image="")
        messagebox.showerror("Caméra", message)

    def _render_preview(self, ppm_bytes: bytes) -> None:
        try:
            self._preview_photo = tk.PhotoImage(master=self, data=ppm_bytes)
        except tk.TclError:
            return
        self.canvas.itemconfigure(self._image_item, image=self._preview_photo)
        self._center_preview()

    def _apply_analysis(self, analysis: EnrollmentAnalysis) -> None:
        self._live_analysis = analysis
        self._live_ok = analysis.quality_ok
        if analysis.quality_ok:
            self._set_hint("Visage détecté — prêt pour la capture.", "ok")
            self.capture_btn.configure(state="normal")
        else:
            level = "warn" if analysis.reason in ("multiple", "too_small", "blurry", "not_frontal", "low_score") else "normal"
            self._set_hint(analysis.message, level)
            self.capture_btn.configure(state="disabled")

    def _on_canvas_configure(self, event: tk.Event) -> None:
        worker = self._worker
        if worker is not None:
            worker.set_preview_size(max(event.width, 160), max(event.height, 120))
        self._center_preview()

    def _center_preview(self) -> None:
        width = max(self.canvas.winfo_width(), 1)
        height = max(self.canvas.winfo_height(), 1)
        self.canvas.coords(self._image_item, width // 2, height // 2)
        self.canvas.coords(self.placeholder, width // 2, height // 2)

    def _show_placeholder(self, visible: bool) -> None:
        self.canvas.itemconfigure(self.placeholder, state="normal" if visible else "hidden")
        self._center_preview()

    # -- capture et enregistrement -------------------------------------------
    def capture(self) -> None:
        worker = self._worker
        if worker is None:
            return
        snapshot = worker.latest()
        if snapshot is None:
            self._set_hint("Aucune image disponible pour le moment — vérifiez la caméra.", "warn")
            return
        frame, result = snapshot
        analysis = result.get("analysis")
        if not isinstance(analysis, EnrollmentAnalysis) or not analysis.quality_ok or analysis.detection is None:
            message = analysis.message if isinstance(analysis, EnrollmentAnalysis) else "Visage non détecté."
            self._set_hint(message, "warn")
            messagebox.showwarning("Capture impossible", message)
            return
        try:
            embedder = self._ensure_embedder()
            captured = capture_face(frame, analysis.detection, embedder, self.config)
        except Exception as error:  # noqa: BLE001 - erreur expliquée à l'administrateur
            messagebox.showerror("Capture impossible", str(error))
            self._set_hint(str(error), "error")
            return

        self._pending = captured
        self._photo_ref = bgr_to_photo(captured.photo, 112, 112, self)
        if self._photo_ref is not None:
            self.photo_label.configure(image=self._photo_ref, text="")
        self.capture_var.set(
            "Photo capturée et descripteur facial calculé. Complétez la fiche puis enregistrez."
        )
        self.capture_btn.configure(text="Capturer à nouveau")
        self.save_btn.configure(state="normal")
        self._set_hint("Photo capturée. Vous pouvez capturer à nouveau ou enregistrer la personne.", "ok")
        self._set_form_status("")

    def save(self) -> None:
        if self._pending is None:
            messagebox.showwarning("Photo manquante", "Capturez d'abord le visage de la personne.")
            return
        notes = self.notes_text.get("1.0", "end-1c").strip()
        try:
            person: Person = self.db.enroll(
                nom=self.vars["nom"].get(),
                prenom=self.vars["prenom"].get(),
                cin=self.vars["cin"].get(),
                fonction=self.vars["fonction"].get(),
                departement=self.vars["departement"].get(),
                telephone=self.vars["telephone"].get(),
                email=self.vars["email"].get(),
                adresse=self.vars["adresse"].get(),
                notes=notes,
                photo=self._pending.photo,
                embedding=self._pending.embedding,
                duplicate_threshold=self.config.duplicate_threshold,
            )
        except (DuplicateCinError, DuplicateFaceError) as error:
            messagebox.showerror("Doublon détecté", str(error))
            self._set_form_status(str(error), error=True)
            return
        except (ValueError, DatabaseError) as error:
            messagebox.showerror("Enregistrement impossible", str(error))
            self._set_form_status(str(error), error=True)
            return
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("Erreur", str(error))
            self._set_form_status(str(error), error=True)
            return

        self.clear_form()
        message = f"Personne enregistrée : {person.nom_complet} (CIN {person.cin})."
        self._set_form_status(message + " Photo et données faciales liées à sa fiche.", success=True)
        self._set_global_status(message)
        messagebox.showinfo(
            "Personne enregistrée",
            f"{person.nom_complet} a été enregistrée avec succès.\n\n"
            "Sa photo de référence et ses données faciales sont enregistrées localement.",
        )
        if callable(self._on_people_changed):
            self._on_people_changed()

    def clear_form(self) -> None:
        for variable in self.vars.values():
            variable.set("")
        self.notes_text.delete("1.0", "end")
        self._pending = None
        self._photo_ref = None
        self.photo_label.configure(image="", text="Aucune photo\ncapturée")
        self.capture_var.set(
            "Aucune photo capturée. La caméra doit afficher un seul visage de face."
        )
        self.save_btn.configure(state="disabled")
        self.capture_btn.configure(text="Capturer le visage")
        self._set_form_status("")

    # -- petits utilitaires ---------------------------------------------------
    def _set_hint(self, text: str, level: str = "normal") -> None:
        styles = {
            "ok": "Success.Status.TLabel",
            "warn": "Warning.Status.TLabel",
            "error": "Error.Status.TLabel",
        }
        self.hint_var.set(text)
        self.hint_label.configure(style=styles.get(level, "Status.TLabel"))

    def _set_form_status(self, text: str, *, success: bool = False, error: bool = False) -> None:
        self.form_status_var.set(text)
        style = "PanelSuccess.TLabel" if success else "PanelError.TLabel" if error else "PanelStatus.TLabel"
        self.form_status_label.configure(style=style)

    # -- cycle de vie ---------------------------------------------------------
    def on_show(self) -> None:
        self._center_preview()

    def on_hide(self) -> None:
        self.stop_camera()

    def shutdown(self) -> None:
        self.stop_camera()
