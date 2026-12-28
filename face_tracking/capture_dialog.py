"""Boîte de dialogue de capture caméra pour remplacer une photo existante."""
from __future__ import annotations

import queue
import tkinter as tk
from tkinter import messagebox, ttk

from .camera import CameraWorker
from .config import DetectorConfig, RecognitionConfig
from .detectors import create_detector
from .enrollment import CapturedFace, EnrollmentAnalysis, analyze_enrollment_frame, capture_face
from .recognition import FaceEmbedder, missing_models_message
from .theme import BG, UI_FONT, VIDEO_BG


class CapturePhotoDialog(tk.Toplevel):
    """Ouvre la caméra, vérifie le visage et renvoie un `CapturedFace` dans `result`."""

    def __init__(
        self,
        master: tk.Misc,
        config: RecognitionConfig | None = None,
        *,
        person_name: str = "",
    ) -> None:
        super().__init__(master)
        self.config = config or RecognitionConfig()
        self.result: CapturedFace | None = None
        self._name = person_name
        self._worker: CameraWorker | None = None
        self._detector = None
        self._embedder: FaceEmbedder | None = None
        self._preview_photo: tk.PhotoImage | None = None
        self._live_analysis: EnrollmentAnalysis | None = None
        self._closing = False

        self.title("Remplacer la photo de référence")
        self.configure(bg=BG)
        self.transient(master.winfo_toplevel())
        self.resizable(True, True)
        width, height = 760, 640
        self.update_idletasks()
        parent_x = master.winfo_toplevel().winfo_rootx()
        parent_y = master.winfo_toplevel().winfo_rooty()
        parent_w = master.winfo_toplevel().winfo_width()
        parent_h = master.winfo_toplevel().winfo_height()
        x = max(0, parent_x + (parent_w - width) // 2)
        y = max(0, parent_y + (parent_h - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(620, 540)

        self.hint_var = tk.StringVar(value="Caméra désactivée.")
        self._build_layout()
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.bind("<Escape>", lambda _e: self._close())
        self.after(30, self._poll)

    def _build_layout(self) -> None:
        header = ttk.Frame(self, padding=(16, 12, 16, 4))
        header.pack(fill="x")
        title = "Remplacer la photo de référence"
        if self._name:
            title += f" — {self._name}"
        ttk.Label(header, text=title, style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Un seul visage de face, net et bien éclairé. La nouvelle photo remplacera l'ancienne.",
            style="Sub.TLabel",
        ).pack(anchor="w")

        body = ttk.Frame(self, padding=(16, 6, 16, 6))
        body.pack(fill="both", expand=True)
        video_box = tk.Frame(body, bg=VIDEO_BG, highlightthickness=1, highlightbackground="#252c36")
        video_box.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(video_box, bg=VIDEO_BG, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self._image_item = self.canvas.create_image(0, 0, anchor="center")
        self.placeholder = self.canvas.create_text(
            0, 0, text="Caméra désactivée\n\nCliquez sur « Démarrer la caméra ».",
            fill="#4d5866", font=(UI_FONT, 12), justify="center",
        )
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        controls = ttk.Frame(self, padding=(16, 4, 16, 4))
        controls.pack(fill="x")
        self.start_btn = ttk.Button(
            controls, text="Démarrer la caméra", style="Accent.TButton", command=self.start_camera
        )
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(
            controls, text="Arrêter", style="Stop.TButton", command=self.stop_camera, state="disabled"
        )
        self.stop_btn.pack(side="left", padx=(8, 0))
        ttk.Button(controls, text="Annuler", command=self._close).pack(side="right")
        self.capture_btn = ttk.Button(
            controls, text="Utiliser cette photo", style="Accent.TButton",
            command=self.capture, state="disabled",
        )
        self.capture_btn.pack(side="right", padx=(0, 8))

        footer = ttk.Frame(self, padding=(16, 4, 16, 12))
        footer.pack(fill="x")
        self.hint_label = ttk.Label(footer, textvariable=self.hint_var, style="Status.TLabel")
        self.hint_label.pack(anchor="w")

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
            messagebox.showerror("Modèles manquants", missing, parent=self)
            self._set_hint(missing, "error")
            return
        try:
            self._ensure_detector()
            self._ensure_embedder()
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("Caméra", str(error), parent=self)
            self._set_hint(str(error), "error")
            return
        worker = CameraWorker(str(self.config.camera_index), self._process_frame)
        worker.set_preview_size(max(self.canvas.winfo_width(), 480), max(self.canvas.winfo_height(), 320))
        self._worker = worker
        worker.start()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.capture_btn.configure(state="disabled")
        self._set_hint("Ouverture de la caméra…", "normal")
        self.canvas.itemconfigure(self.placeholder, state="hidden")

    def stop_camera(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.stop()
        self._live_analysis = None
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.capture_btn.configure(state="disabled")
        self._set_hint("Caméra arrêtée.", "normal")
        self._preview_photo = None
        self.canvas.itemconfigure(self._image_item, image="")
        self.canvas.itemconfigure(self.placeholder, state="normal")
        self._center()

    def _process_frame(self, frame, _index: int):
        analysis = analyze_enrollment_frame(frame, self._detector, self.config)
        return analysis.annotated, {"analysis": analysis}

    def _poll(self) -> None:
        if self._closing:
            return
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
                    elif kind == "error":
                        self._camera_error(str(message))
                        break
            except queue.Empty:
                pass
        if not self._closing:
            self.after(30, self._poll)

    def _camera_error(self, message: str) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.stop()
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.capture_btn.configure(state="disabled")
        self._set_hint(message, "error")
        self.canvas.itemconfigure(self._image_item, image="")
        self.canvas.itemconfigure(self.placeholder, state="normal")
        messagebox.showerror("Caméra", message, parent=self)

    def _render_preview(self, ppm_bytes: bytes) -> None:
        try:
            self._preview_photo = tk.PhotoImage(master=self, data=ppm_bytes)
        except tk.TclError:
            return
        self.canvas.itemconfigure(self._image_item, image=self._preview_photo)
        self._center()

    def _apply_analysis(self, analysis: EnrollmentAnalysis) -> None:
        self._live_analysis = analysis
        if analysis.quality_ok:
            self._set_hint("Visage détecté — prêt pour la capture.", "ok")
            self.capture_btn.configure(state="normal")
        else:
            self._set_hint(analysis.message, "warn" if analysis.reason != "no_face" else "normal")
            self.capture_btn.configure(state="disabled")

    def _on_canvas_configure(self, event: tk.Event) -> None:
        worker = self._worker
        if worker is not None:
            worker.set_preview_size(max(event.width, 160), max(event.height, 120))
        self._center()

    def _center(self) -> None:
        width = max(self.canvas.winfo_width(), 1)
        height = max(self.canvas.winfo_height(), 1)
        self.canvas.coords(self._image_item, width // 2, height // 2)
        self.canvas.coords(self.placeholder, width // 2, height // 2)

    def capture(self) -> None:
        worker = self._worker
        if worker is None:
            return
        snapshot = worker.latest()
        if snapshot is None:
            self._set_hint("Aucune image disponible pour le moment.", "warn")
            return
        frame, result = snapshot
        analysis = result.get("analysis")
        if not isinstance(analysis, EnrollmentAnalysis) or not analysis.quality_ok or analysis.detection is None:
            message = analysis.message if isinstance(analysis, EnrollmentAnalysis) else "Visage non détecté."
            self._set_hint(message, "warn")
            messagebox.showwarning("Capture impossible", message, parent=self)
            return
        try:
            captured = capture_face(frame, analysis.detection, self._ensure_embedder(), self.config)
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("Capture impossible", str(error), parent=self)
            self._set_hint(str(error), "error")
            return
        self.result = captured
        self._close()

    def _set_hint(self, text: str, level: str = "normal") -> None:
        styles = {
            "ok": "Success.Status.TLabel",
            "warn": "Warning.Status.TLabel",
            "error": "Error.Status.TLabel",
        }
        self.hint_var.set(text)
        self.hint_label.configure(style=styles.get(level, "Status.TLabel"))

    def _close(self) -> None:
        self._closing = True
        self.stop_camera()
        try:
            self.grab_release()
        except tk.TclError:
            pass
        self.destroy()
