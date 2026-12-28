"""Fil de capture caméra réutilisable par les espaces Enregistrement et Reconnaissance.

Le fil de capture ne touche jamais à Tkinter : il ouvre la source avec
`VideoSource` (même code que le suivi), applique une fonction de traitement
(`processor`) à chaque image, puis dépose l'aperçu encodé en PPM et son état
dans des files. Le fil principal Tkinter lit ces files dans sa boucle `poll`.
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from .video import VideoSource

Processor = Callable[[np.ndarray, int], tuple[np.ndarray, dict[str, Any]]]


def fit_preview(frame: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
    """Réduit l'image pour l'aperçu, sans jamais l'agrandir."""
    height, width = frame.shape[:2]
    max_width = max(int(max_width), 160)
    max_height = max(int(max_height), 120)
    ratio = min(max_width / max(width, 1), max_height / max(height, 1), 1.0)
    if ratio >= 1.0:
        return frame
    return cv2.resize(frame, (int(width * ratio), int(height * ratio)), interpolation=cv2.INTER_AREA)


class CameraWorker:
    """Lit une webcam (ou une vidéo/image) dans un fil séparé.

    Messages déposés dans `message_queue` :
        ("opened", "webcam 0 (640x480)")
        ("stopped", None)
        ("error", "message lisible")

    Chaque élément de `frame_queue` est un couple `(ppm_bytes, result_dict)`.
    Le dernier brut non annoté + son état sont accessibles via `latest()` pour
    la capture d'une photo.
    """

    def __init__(
        self,
        source: str | int = 0,
        processor: Processor | None = None,
        *,
        mirror: bool = False,
    ) -> None:
        self.source_value = str(source)
        self.processor = processor or (lambda frame, _index: (frame, {}))
        self.mirror = mirror
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest: tuple[np.ndarray, dict[str, Any]] | None = None
        self._preview_size = (860, 520)
        self.frame_queue: queue.Queue = queue.Queue(maxsize=2)
        self.message_queue: queue.Queue = queue.Queue()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def set_preview_size(self, width: int, height: int) -> None:
        """Dimensions de l'aperçu (lues par le fil de capture)."""
        with self._lock:
            self._preview_size = (max(int(width), 160), max(int(height), 120))

    def latest(self) -> tuple[np.ndarray, dict[str, Any]] | None:
        """Copie du dernier couple (image brute, état) ou None."""
        with self._lock:
            if self._latest is None:
                return None
            frame, result = self._latest
            return frame.copy(), dict(result)

    def start(self) -> bool:
        if self.is_running:
            return False
        self._stop_event.clear()
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        while not self.message_queue.empty():
            try:
                self.message_queue.get_nowait()
            except queue.Empty:
                break
        with self._lock:
            self._latest = None
        self._thread = threading.Thread(target=self._run, name="camera-worker", daemon=True)
        self._thread.start()
        return True

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def _run(self) -> None:
        source: VideoSource | None = None
        try:
            source = VideoSource(self.source_value)
            self.message_queue.put(("opened", f"{source.label} ({source.width}x{source.height})"))
            frames = 0
            last_time: float | None = None
            fps = 0.0
            while not self._stop_event.is_set():
                ok, frame = source.read()
                if not ok or frame is None:
                    if source.is_image:
                        break
                    self.message_queue.put((
                        "error",
                        "Flux caméra interrompu (caméra débranchée ou inaccessible).",
                    ))
                    return
                frames += 1
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                annotated, result = self.processor(frame, frames)
                now = time.perf_counter()
                if last_time is not None:
                    instant = 1.0 / max(now - last_time, 1e-6)
                    fps = instant if fps == 0.0 else 0.85 * fps + 0.15 * instant
                last_time = now
                result = dict(result)
                result["fps"] = fps
                result["frame_index"] = frames
                with self._lock:
                    self._latest = (frame.copy(), result)
                    preview_size = self._preview_size
                preview = fit_preview(annotated, preview_size[0], preview_size[1])
                ok_encoded, buffer = cv2.imencode(".ppm", preview)
                if not ok_encoded:
                    continue
                try:
                    if self.frame_queue.full():
                        self.frame_queue.get_nowait()
                    self.frame_queue.put_nowait((buffer.tobytes(), result))
                except queue.Full:
                    pass
                if source.is_image:
                    break
            self.message_queue.put(("stopped", None))
        except Exception as error:  # noqa: BLE001 - message remonté à l'interface
            self.message_queue.put(("error", str(error)))
        finally:
            if source is not None:
                source.release()
            with self._lock:
                self._latest = None
