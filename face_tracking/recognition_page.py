"""Espace « Reconnaissance » : identification temps réel avec validation manuelle.

La caméra est lue dans un fil séparé (`CameraWorker`) qui exécute
`RecognitionSession` image par image. Le fil Tkinter affiche l'aperçu annoté,
la fiche de la personne proposée et les actions de l'administrateur.

Règles d'affichage :

* aucune information personnelle n'apparaît tant que le statut n'est pas
  « candidate » ou « validated » (donc jamais pour « unknown », « refused »…) ;
* si une personne différente ou inconnue est détectée, la fiche précédente est
  immédiatement effacée ;
* « Valider » et « Refuser » sont les seuls moyens d'enregistrer une identité.
"""
from __future__ import annotations

import queue
import tkinter as tk
from dataclasses import replace
from tkinter import messagebox, ttk

from .camera import CameraWorker
from .config import RecognitionConfig
from .database import Person, PersonDatabase, ValidationRecord
from .recognition import (
    RecognitionEngine,
    RecognitionOutcome,
    RecognitionSession,
    missing_models_message,
)
from .theme import BORDER, MUTED, UI_FONT, VIDEO_BG
from .widgets import bgr_to_photo

_DETAIL_FIELDS = (
    ("cin", "CIN"),
    ("fonction", "Fonction / Poste"),
    ("departement", "Département / Service"),
    ("telephone", "Téléphone"),
    ("email", "E-mail"),
    ("adresse", "Adresse"),
    ("notes", "Autres informations"),
)

_STATUS_STYLES = {
    "unknown": "Error.Status.TLabel",
    "refused": "Error.Status.TLabel",
    "candidate": "Success.Status.TLabel",
    "validated": "Success.Status.TLabel",
    "multiple": "Warning.Status.TLabel",
    "too_small": "Warning.Status.TLabel",
    "empty_gallery": "Warning.Status.TLabel",
    "analyzing": "Warning.Status.TLabel",
}


class RecognitionPage(ttk.Frame):
    """Reconnaissance en temps réel et validation manuelle des identités."""

    def __init__(
        self,
        master: tk.Misc,
        db: PersonDatabase,
        config: RecognitionConfig | None = None,
        *,
        set_status: object = None,
    ) -> None:
        super().__init__(master, style="TFrame", padding=(18, 12, 18, 8))
        self.db = db
        self.base_config = config or RecognitionConfig()
        self._set_global_status = set_status or (lambda *_a, **_k: None)

        self.threshold_var = tk.DoubleVar(value=self.base_config.threshold * 100.0)
        self.threshold_label_var = tk.StringVar(value=f"{self.base_config.threshold * 100.0:.0f} %")
        self.liveness_check_var = tk.BooleanVar(value=self.base_config.liveness_enabled)
        self.camera_var = tk.StringVar(value=str(self.base_config.camera_index))

        self.live_status_var = tk.StringVar(value="Caméra arrêtée.")
        self.counter_var = tk.StringVar(value="")
        self.identity_name_var = tk.StringVar(value="Aucune correspondance")
        self.detail_vars: dict[str, tk.StringVar] = {
            name: tk.StringVar(value="—") for name, _label in _DETAIL_FIELDS
        }
        self.confidence_var = tk.StringVar(value="Confiance : —")
        self.liveness_status_var = tk.StringVar(value="Vivacité : —")
        self.confirmation_var = tk.StringVar(value="")

        self._worker: CameraWorker | None = None
        self._session: RecognitionSession | None = None
        self._engine: RecognitionEngine | None = None
        self._poll_job: str | None = None
        self._closing = False
        self._preview_photo: tk.PhotoImage | None = None
        self._photo_photo: tk.PhotoImage | None = None
        self._shown_person_id: int | None = None
        self._last_outcome: RecognitionOutcome | None = None

        self._build_layout()
        self._reset_display("Caméra arrêtée. Choisissez une source puis cliquez sur « Démarrer la caméra ».")
        self._poll_job = self.after(25, self._poll)

    # -- construction de l'interface -----------------------------------------
    def _build_layout(self) -> None:
        ttk.Label(self, text="Reconnaissance en temps réel", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            self,
            text=(
                "La caméra propose une identité après plusieurs images stables ; "
                "vous validez ou refusez toujours manuellement."
            ),
            style="Sub.TLabel",
        ).pack(anchor="w")

        controls = ttk.Frame(self, style="Panel.TFrame", padding=(12, 8))
        controls.pack(fill="x", pady=(10, 8))

        ttk.Label(controls, text="Source", style="Panel.TLabel").pack(side="left", padx=(0, 4))
        self.camera_combo = ttk.Combobox(
            controls, textvariable=self.camera_var, values=("0", "1", "2"),
            width=4, state="readonly",
        )
        self.camera_combo.pack(side="left")
        self.start_btn = ttk.Button(
            controls, text="Démarrer la caméra", style="Accent.TButton", command=self.start_camera
        )
        self.start_btn.pack(side="left", padx=(8, 0))
        self.stop_btn = ttk.Button(
            controls, text="Arrêter", style="Stop.TButton", command=self.stop_camera, state="disabled"
        )
        self.stop_btn.pack(side="left", padx=(6, 0))

        right = ttk.Frame(controls, style="Panel.TFrame")
        right.pack(side="right")
        ttk.Label(right, text="Seuil", style="Panel.TLabel").pack(side="left", padx=(0, 4))
        self.threshold_scale = ttk.Scale(
            right, from_=30.0, to=90.0, orient="horizontal", length=130,
            variable=self.threshold_var, command=self._on_threshold_change,
        )
        self.threshold_scale.pack(side="left")
        ttk.Label(right, textvariable=self.threshold_label_var, style="Panel.TLabel",
                  width=5).pack(side="left", padx=(4, 10))
        self.liveness_check = ttk.Checkbutton(
            right, text="Vivacité obligatoire", variable=self.liveness_check_var
        )
        self.liveness_check.pack(side="left")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)

        # Colonne gauche : aperçu caméra et état courant
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)

        video_box = tk.Frame(left, bg=VIDEO_BG, highlightthickness=1, highlightbackground="#252c36")
        video_box.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(video_box, bg=VIDEO_BG, highlightthickness=0, bd=0, height=430)
        self.canvas.pack(fill="both", expand=True)
        self._image_item = self.canvas.create_image(0, 0, anchor="center")
        self._placeholder_item = self.canvas.create_text(
            0, 0, text="Caméra désactivée", fill="#4d5866", font=(UI_FONT, 12),
            justify="center", width=420,
        )
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        status_row = ttk.Frame(left)
        status_row.pack(fill="x", pady=(8, 0))
        self.live_status_label = ttk.Label(
            status_row, textvariable=self.live_status_var, style="Status.TLabel",
            wraplength=420, justify="left",
        )
        self.live_status_label.pack(side="left", anchor="w")
        ttk.Label(status_row, textvariable=self.counter_var, style="Status.TLabel").pack(
            side="right", anchor="e"
        )

        ttk.Frame(body, width=14).pack(side="left")

        # Colonne droite : fiche de la personne proposée
        panel = ttk.Frame(body, style="Panel.TFrame", padding=14)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        panel.configure(width=400)

        ttk.Label(panel, text="FICHE DE LA PERSONNE", style="Section.TLabel").pack(anchor="w")
        self.identity_name_label = ttk.Label(
            panel, textvariable=self.identity_name_var, style="PanelMutedTitle.TLabel",
            wraplength=350, justify="left",
        )
        self.identity_name_label.pack(anchor="w", pady=(6, 8))

        photo_box = tk.Frame(
            panel, bg=VIDEO_BG, width=124, height=124,
            highlightthickness=1, highlightbackground=BORDER,
        )
        photo_box.pack(anchor="w")
        photo_box.pack_propagate(False)
        self.photo_label = tk.Label(
            photo_box, bg=VIDEO_BG, fg=MUTED, text="Aucune photo",
            font=(UI_FONT, 8), justify="center",
        )
        self.photo_label.pack(fill="both", expand=True)

        details = ttk.Frame(panel, style="Panel.TFrame")
        details.pack(fill="x", pady=(10, 0))
        details.grid_columnconfigure(1, weight=1)
        for row, (name, label) in enumerate(_DETAIL_FIELDS):
            ttk.Label(details, text=label, style="FieldLabel.TLabel").grid(
                row=row, column=0, sticky="nw", padx=(0, 10), pady=(4, 0)
            )
            ttk.Label(
                details, textvariable=self.detail_vars[name], style="Panel.TLabel",
                wraplength=245, justify="left",
            ).grid(row=row, column=1, sticky="w", pady=(4, 0))

        confidence_frame = ttk.Frame(panel, style="Panel.TFrame")
        confidence_frame.pack(fill="x", pady=(12, 0))
        ttk.Label(
            confidence_frame, textvariable=self.confidence_var, style="Panel.TLabel",
            wraplength=360, justify="left",
        ).pack(anchor="w")
        self.confidence_bar = ttk.Progressbar(
            confidence_frame, style="Confidence.Horizontal.TProgressbar",
            orient="horizontal", mode="determinate", maximum=100.0, value=0.0,
        )
        self.confidence_bar.pack(fill="x", pady=(5, 0))

        self.liveness_status_label = ttk.Label(
            panel, textvariable=self.liveness_status_var, style="PanelStatus.TLabel",
            wraplength=360, justify="left",
        )
        self.liveness_status_label.pack(anchor="w", pady=(10, 0))

        actions = ttk.Frame(panel, style="Panel.TFrame")
        actions.pack(fill="x", pady=(12, 0))
        self.validate_btn = ttk.Button(
            actions, text="Valider", style="Success.TButton", command=self.validate_current,
            state="disabled",
        )
        self.validate_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.refuse_btn = ttk.Button(
            actions, text="Refuser", style="Danger.TButton", command=self.refuse_current,
            state="disabled",
        )
        self.refuse_btn.pack(side="left", fill="x", expand=True, padx=(4, 0))

        secondary = ttk.Frame(panel, style="Panel.TFrame")
        secondary.pack(fill="x", pady=(8, 0))
        self.restart_btn = ttk.Button(
            secondary, text="Relancer la vivacité", style="Small.TButton",
            command=self.restart_liveness, state="disabled",
        )
        self.restart_btn.pack(side="left")
        self.reset_btn = ttk.Button(
            secondary, text="Réinitialiser", style="Small.TButton",
            command=self.reset_session, state="disabled",
        )
        self.reset_btn.pack(side="right")

        self.confirmation_label = ttk.Label(
            panel, textvariable=self.confirmation_var, style="PanelStatus.TLabel",
            wraplength=360, justify="left",
        )
        self.confirmation_label.pack(anchor="w", pady=(10, 0))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        width = max(int(getattr(event, "width", 0)), 1)
        height = max(int(getattr(event, "height", 0)), 1)
        self.canvas.coords(self._image_item, width // 2, height // 2)
        self.canvas.coords(self._placeholder_item, width // 2, height // 2)
        worker = self._worker
        if worker is not None and worker.is_running:
            worker.set_preview_size(width, height)

    def _on_threshold_change(self, value: str) -> None:
        try:
            self.threshold_label_var.set(f"{float(value):.0f} %")
        except (TypeError, ValueError):
            pass

    def _set_global(self, message: str) -> None:
        self._set_global_status(message)

    # -- caméra ---------------------------------------------------------------
    def _current_config(self) -> RecognitionConfig:
        threshold = max(0.30, min(0.90, round(float(self.threshold_var.get()) / 100.0, 2)))
        return replace(
            self.base_config,
            threshold=threshold,
            duplicate_threshold=max(self.base_config.duplicate_threshold, threshold),
            liveness_enabled=bool(self.liveness_check_var.get()),
        )

    def _process_frame(self, frame, _index: int):
        session = self._session
        if session is None:
            return frame, {}
        outcome = session.process(frame)
        return outcome.frame, {"outcome": outcome}

    def start_camera(self) -> None:
        if self._worker is not None and self._worker.is_running:
            return
        missing = missing_models_message()
        if missing:
            self._set_live_status(missing, "error")
            messagebox.showerror("Modèles manquants", missing)
            return
        try:
            config = self._current_config()
            engine = RecognitionEngine.create()
            session = RecognitionSession(engine, self.db.list_people, config)
        except Exception as error:  # noqa: BLE001 - message clair à l'écran
            self._set_live_status(str(error), "error")
            messagebox.showerror("Reconnaissance", str(error))
            return

        source = self.camera_var.get().strip() or "0"
        worker = CameraWorker(source, self._process_frame)
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width < 50 or height < 50:
            width, height = 620, 430
        worker.set_preview_size(width, height)

        self._engine = engine
        self._session = session
        self._worker = worker
        self._reset_display("Ouverture de la caméra…")
        worker.start()
        self._set_controls_running(True)

    def stop_camera(self) -> None:
        self._finish_camera("Caméra arrêtée.")

    def _finish_camera(self, message: str) -> None:
        worker = self._worker
        self._worker = None
        self._session = None
        engine = self._engine
        self._engine = None
        if worker is not None:
            worker.stop()
        if engine is not None:
            try:
                engine.close()
            except Exception:  # noqa: BLE001
                pass
        self._reset_display(message)
        self._set_controls_running(False)

    def _set_controls_running(self, running: bool) -> None:
        self.start_btn.configure(state="disabled" if running else "normal")
        self.stop_btn.configure(state="normal" if running else "disabled")
        self.camera_combo.configure(state="disabled" if running else "readonly")
        self.threshold_scale.configure(state="disabled" if running else "normal")
        self.liveness_check.configure(state="disabled" if running else "normal")

    def _poll(self) -> None:
        self._poll_job = None
        if self._closing:
            return
        worker = self._worker
        if worker is not None:
            while True:
                try:
                    kind, payload = worker.message_queue.get_nowait()
                except queue.Empty:
                    break
                self._handle_message(worker, kind, payload)
                if self._worker is not worker:
                    break
            if self._worker is worker:
                latest_frame: tuple[bytes, dict] | None = None
                while True:
                    try:
                        latest_frame = worker.frame_queue.get_nowait()
                    except queue.Empty:
                        break
                if latest_frame is not None:
                    self._render_preview(latest_frame[0])
                snapshot = worker.latest()
                if snapshot is not None and self._session is not None:
                    _frame, info = snapshot
                    outcome = info.get("outcome")
                    if isinstance(outcome, RecognitionOutcome):
                        self._apply_outcome(outcome)
        if not self._closing:
            self._poll_job = self.after(25, self._poll)

    def _handle_message(self, worker: CameraWorker, kind: str, payload: object) -> None:
        if self._worker is not worker:
            return
        if kind == "opened":
            self._set_live_status(f"Caméra ouverte : {payload}", "normal")
        elif kind == "error":
            self._finish_camera("Caméra indisponible.")
            self._set_live_status(str(payload), "error")
            messagebox.showerror("Caméra", str(payload))
        elif kind == "stopped":
            self._finish_camera("Flux caméra terminé.")

    # -- rendu de l'aperçu ----------------------------------------------------
    def _render_preview(self, ppm_bytes: bytes) -> None:
        try:
            photo = tk.PhotoImage(master=self.canvas, data=ppm_bytes)
        except tk.TclError:
            return
        self._preview_photo = photo
        self.canvas.itemconfigure(self._image_item, image=photo, state="normal")
        self.canvas.itemconfigure(self._placeholder_item, state="hidden")

    def _show_placeholder(self, text: str) -> None:
        self._preview_photo = None
        self.canvas.itemconfigure(self._image_item, image="", state="hidden")
        self.canvas.itemconfigure(self._placeholder_item, text=text, state="normal")

    def _reset_display(self, placeholder: str) -> None:
        self._last_outcome = None
        self._shown_person_id = None
        self._show_placeholder(placeholder)
        self.live_status_var.set(placeholder)
        self.live_status_label.configure(style="Status.TLabel")
        self.counter_var.set("")
        self.identity_name_var.set("Aucune correspondance")
        self.identity_name_label.configure(style="PanelMutedTitle.TLabel")
        for variable in self.detail_vars.values():
            variable.set("—")
        self._photo_photo = None
        self.photo_label.configure(image="", text="Aucune photo")
        self.confidence_var.set("Confiance : —")
        self.confidence_bar.configure(value=0.0)
        self.liveness_status_var.set("Vivacité : —")
        self.liveness_status_label.configure(style="PanelStatus.TLabel")
        self.confirmation_var.set("")
        self.confirmation_label.configure(style="PanelStatus.TLabel")
        self._set_buttons(validate=False, refuse=False, restart=False, reset=False)

    def _set_live_status(self, message: str, level: str = "normal") -> None:
        self.live_status_var.set(message)
        style = {
            "error": "Error.Status.TLabel",
            "success": "Success.Status.TLabel",
            "warning": "Warning.Status.TLabel",
        }.get(level, "Status.TLabel")
        self.live_status_label.configure(style=style)
        if level == "error":
            self._show_placeholder(message)

    def _set_buttons(self, *, validate: bool, refuse: bool, restart: bool, reset: bool) -> None:
        self.validate_btn.configure(state="normal" if validate else "disabled")
        self.refuse_btn.configure(state="normal" if refuse else "disabled")
        self.restart_btn.configure(state="normal" if restart else "disabled")
        self.reset_btn.configure(state="normal" if reset else "disabled")

    # -- affichage d'un résultat ----------------------------------------------
    def _apply_outcome(self, outcome: RecognitionOutcome) -> None:
        self._last_outcome = outcome
        self.live_status_var.set(outcome.message or "")
        self.live_status_label.configure(
            style=_STATUS_STYLES.get(outcome.status, "Status.TLabel")
        )
        self.counter_var.set(
            f"Visages : {outcome.face_count}   ·   FPS : {outcome.fps:4.1f}"
            f"   ·   Seuil : {outcome.threshold * 100:.0f} %"
        )

        person = outcome.person
        person_id = person.id if person is not None else None
        if person_id != self._shown_person_id:
            self._shown_person_id = person_id
            self._show_person(person)

        self._update_identity_title(outcome, person)
        self._update_confidence(outcome, person)
        self._update_liveness(outcome, person)
        self._update_confirmation(outcome)

        session = self._session
        liveness_enabled = bool(session.config.liveness_enabled) if session is not None else False
        can_restart = (
            outcome.person is not None
            and outcome.status == "candidate"
            and liveness_enabled
            and outcome.liveness.state in ("pending", "failed")
        )
        self._set_buttons(
            validate=outcome.can_validate and outcome.status == "candidate",
            refuse=outcome.can_refuse and outcome.status == "candidate",
            restart=can_restart,
            reset=self._worker is not None,
        )

    def _show_person(self, person: Person | None) -> None:
        if person is None:
            for variable in self.detail_vars.values():
                variable.set("—")
            self._photo_photo = None
            self.photo_label.configure(image="", text="Aucune photo")
            return
        values = {
            "cin": person.cin,
            "fonction": person.fonction,
            "departement": person.departement,
            "telephone": person.telephone,
            "email": person.email,
            "adresse": person.adresse,
            "notes": person.notes,
        }
        for name, variable in self.detail_vars.items():
            variable.set(values.get(name) or "—")
        image = self.db.load_photo(person)
        photo = bgr_to_photo(image, 124, 124, self)
        if photo is not None:
            self._photo_photo = photo
            self.photo_label.configure(image=photo, text="")
        else:
            self._photo_photo = None
            self.photo_label.configure(image="", text="Photo absente")

    def _update_identity_title(self, outcome: RecognitionOutcome, person: Person | None) -> None:
        status = outcome.status
        if person is not None and status in ("candidate", "validated"):
            text = person.nom_complet
            style = "PanelSuccessTitle.TLabel" if status == "validated" else "PanelTitle.TLabel"
        elif status == "unknown":
            text, style = "Personne inconnue", "PanelErrorTitle.TLabel"
        elif status == "refused":
            text, style = "Correspondance refusée", "PanelErrorTitle.TLabel"
        elif status == "multiple":
            text, style = "Plusieurs visages détectés", "PanelWarningTitle.TLabel"
        elif status == "too_small":
            text, style = "Visage trop petit", "PanelWarningTitle.TLabel"
        elif status == "empty_gallery":
            text, style = "Aucune personne enregistrée", "PanelWarningTitle.TLabel"
        elif status == "analyzing":
            text, style = "Analyse en cours…", "PanelMutedTitle.TLabel"
        else:
            text, style = "Aucun visage détecté", "PanelMutedTitle.TLabel"
        self.identity_name_var.set(text)
        self.identity_name_label.configure(style=style)

    def _update_confidence(self, outcome: RecognitionOutcome, person: Person | None) -> None:
        if person is None:
            self.confidence_var.set("Confiance : —")
            self.confidence_bar.configure(value=0.0)
            return
        percent = max(0.0, min(100.0, outcome.score * 100.0))
        margin_text = ""
        if outcome.second_score > 0.0:
            margin_text = f"   ·   Écart 2e : {outcome.margin * 100:.0f} pts"
        self.confidence_var.set(
            f"Confiance : {percent:.0f} %   ·   Seuil : {outcome.threshold * 100:.0f} %{margin_text}"
        )
        self.confidence_bar.configure(value=percent)

    def _update_liveness(self, outcome: RecognitionOutcome, person: Person | None) -> None:
        if person is None:
            self.liveness_status_var.set("Vivacité : —")
            self.liveness_status_label.configure(style="PanelStatus.TLabel")
            return
        status = outcome.liveness
        if status.state == "disabled":
            self.liveness_status_var.set("Vivacité : désactivée — validation possible.")
            style = "PanelWarning.TLabel"
        elif status.state == "passed":
            self.liveness_status_var.set("Vivacité : confirmée.")
            style = "PanelSuccess.TLabel"
        elif status.state == "failed":
            self.liveness_status_var.set(status.message)
            style = "PanelError.TLabel"
        else:
            self.liveness_status_var.set(f"Vivacité : {status.message}")
            style = "PanelWarning.TLabel"
        self.liveness_status_label.configure(style=style)

    @staticmethod
    def _format_time(date_heure: str) -> str:
        text = str(date_heure or "")
        if "T" in text:
            time_part = text.split("T", 1)[1]
            if len(time_part) >= 5:
                return time_part[:5]
            return text
        return text

    def _update_confirmation(self, outcome: RecognitionOutcome) -> None:
        record: ValidationRecord | None = outcome.last_validation
        status = outcome.status
        if status == "refused":
            self.confirmation_var.set(
                "Refus enregistré : la correspondance n'est pas considérée comme identifiée."
            )
            style = "PanelError.TLabel"
        elif record is not None and record.resultat == "valide":
            self.confirmation_var.set(
                f"Identité validée : {record.nom_complet} à {self._format_time(record.date_heure)}"
                f" (confiance {record.confiance * 100:.0f} %)."
            )
            style = "PanelSuccess.TLabel"
        elif status == "candidate":
            if outcome.can_validate:
                self.confirmation_var.set(
                    "Validation manuelle requise : vérifiez la fiche puis cliquez sur "
                    "« Valider » ou « Refuser »."
                )
                style = "PanelWarning.TLabel"
            elif outcome.liveness.state == "failed":
                self.confirmation_var.set(
                    "Validation impossible : la vivacité n'a pas été confirmée. "
                    "Relancez la vivacité ou refusez la correspondance."
                )
                style = "PanelError.TLabel"
            else:
                self.confirmation_var.set(
                    "Correspondance en attente : vérification de la vivacité en cours."
                )
                style = "PanelWarning.TLabel"
        elif status == "unknown":
            self.confirmation_var.set(
                outcome.detail or "Aucune identité n'est affichée sans correspondance fiable."
            )
            style = "PanelStatus.TLabel"
        elif status == "empty_gallery":
            self.confirmation_var.set(
                "Enregistrez une première personne dans l'espace « Enregistrement »."
            )
            style = "PanelWarning.TLabel"
        else:
            self.confirmation_var.set("")
            style = "PanelStatus.TLabel"
        self.confirmation_label.configure(style=style)

    # -- actions de l'administrateur -----------------------------------------
    def _persist(self, record: ValidationRecord) -> ValidationRecord:
        return self.db.record_validation(
            record.personne_id,
            record.resultat,
            record.confiance,
            date_heure=record.date_heure,
            nom_complet=record.nom_complet,
        )

    def validate_current(self) -> None:
        session = self._session
        if session is None:
            return
        try:
            record = session.validate_current(persist=self._persist)
        except Exception as error:  # noqa: BLE001 - base indisponible ou erreur SQLite
            messagebox.showerror("Validation impossible", str(error))
            return
        if record is None:
            messagebox.showwarning(
                "Validation impossible",
                "Aucune correspondance stable et vérifiée par la vivacité n'est disponible.",
            )
            return
        self.confirmation_var.set(
            f"Identité validée : {record.nom_complet} à {self._format_time(record.date_heure)}"
            f" (confiance {record.confiance * 100:.0f} %)."
        )
        self.confirmation_label.configure(style="PanelSuccess.TLabel")
        self._set_live_status(f"Identité validée : {record.nom_complet}.", "success")
        self.validate_btn.configure(state="disabled")
        self.restart_btn.configure(state="disabled")
        self._set_global(f"Identité validée : {record.nom_complet}")

    def refuse_current(self) -> None:
        session = self._session
        if session is None:
            return
        try:
            record = session.refuse_current(persist=self._persist)
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("Refus impossible", str(error))
            return
        if record is None:
            messagebox.showwarning(
                "Refus impossible",
                "Aucune correspondance stable n'est disponible pour un refus.",
            )
            return
        self.confirmation_var.set(
            "Refus enregistré : la correspondance n'est pas considérée comme identifiée."
        )
        self.confirmation_label.configure(style="PanelError.TLabel")
        self._set_global(f"Correspondance refusée : {record.nom_complet}")

    def restart_liveness(self) -> None:
        session = self._session
        if session is None:
            return
        if session.restart_liveness():
            self.liveness_status_var.set(
                "Vivacité : relancée — tournez légèrement la tête à gauche ou à droite."
            )
            self.liveness_status_label.configure(style="PanelWarning.TLabel")
            self.restart_btn.configure(state="disabled")

    def reset_session(self) -> None:
        session = self._session
        if session is None:
            return
        session.reset()
        self._set_global("Session de reconnaissance réinitialisée.")
        self._reset_display("Session réinitialisée — placez un visage devant la caméra.")

    # -- cycle de vie ---------------------------------------------------------
    def on_show(self) -> None:
        pass

    def on_hide(self) -> None:
        self.stop_camera()

    def shutdown(self) -> None:
        self._closing = True
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except tk.TclError:
                pass
            self._poll_job = None
        self._finish_camera("Caméra arrêtée.")
