"""Reconnaissance faciale : descripteurs SFace, correspondance et vivacité.

Tout est local et gratuit :

* **YuNet** (`cv2.FaceDetectorYN`, déjà utilisé pour le suivi) localise les
  visages et fournit 5 points de repère ;
* **SFace** (`cv2.FaceRecognizerSF`, modèle ONNX OpenCV Zoo) aligne le visage
  et calcule un descripteur de 128 nombres. Deux descripteurs sont comparés par
  similarité cosinus ; le seuil est configurable (`RecognitionConfig.threshold`).

Règles de sécurité appliquées par `RecognitionSession` :

* aucune identité n'est affichée tant que la même personne n'a pas été
  retrouvée sur plusieurs images consécutives ;
* une correspondance n'est acceptée que si le meilleur score dépasse le seuil
  **et** dépasse le deuxième meilleur profil d'une marge suffisante ; sinon le
  visage est traité comme « Personne inconnue » ;
* aucune validation n'est automatique : l'administrateur doit cliquer sur
  « Valider » (ou « Refuser ») ;
* si la vivacité est activée, le défi de mouvement de tête doit être réussi
  avant de pouvoir valider.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from .config import DetectorConfig, RecognitionConfig
from .database import Person, ValidationRecord, normalize_embedding
from .detectors import (
    Detection,
    FaceDetector,
    create_detector,
    model_path,
    yunet_available,
)

SFACE_MODEL = "face_recognition_sface_2021dec.onnx"

GREEN = (110, 220, 130)
RED = (90, 90, 245)
AMBER = (60, 190, 245)
GRAY = (170, 170, 170)
WHITE = (240, 240, 240)
DARK = (16, 18, 22)
BANNER_COLORS = {
    "no_face": GRAY,
    "multiple": AMBER,
    "too_small": AMBER,
    "empty_gallery": AMBER,
    "analyzing": AMBER,
    "unknown": RED,
    "refused": RED,
    "candidate": GREEN,
    "validated": GREEN,
}


class RecognitionError(RuntimeError):
    """Erreur de chargement ou d'utilisation des modèles de reconnaissance."""


def sface_model_path() -> Path:
    return model_path(SFACE_MODEL)


def sface_available() -> bool:
    """Vrai si OpenCV expose FaceRecognizerSF et si le modèle SFace est présent."""
    return hasattr(cv2, "FaceRecognizerSF") and sface_model_path().exists()


def missing_models_message() -> str | None:
    """Message clair listant les modèles manquants, ou None si tout est prêt."""
    missing: list[str] = []
    if not hasattr(cv2, "FaceDetectorYN") or not yunet_available():
        missing.append("YuNet (détection)")
    if not hasattr(cv2, "FaceRecognizerSF"):
        missing.append("FaceRecognizerSF (OpenCV < 5 requis)")
    elif not sface_available():
        missing.append("SFace (reconnaissance)")
    if not missing:
        return None
    return (
        "Modèle(s) manquant(s) : " + ", ".join(missing) + ".\n"
        "Lancez :  python tools/fetch_models.py"
    )


def ascii_text(text: str) -> str:
    """Retire les accents : la police OpenCV ne les affiche pas."""
    import unicodedata

    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(char for char in decomposed if not unicodedata.combining(char))


# -- géométrie et qualité ------------------------------------------------------
def landmark_metrics(landmarks: Sequence[Sequence[float]]) -> float:
    """Proxy d'angle de lacet à partir des 5 points YuNet.

    Les points sont, dans l'ordre : œil droit, œil gauche, bout du nez, coin
    droit de la bouche, coin gauche de la bouche. On compare la position du nez
    à la ligne médiane estimée entre les yeux et la bouche, en fraction de la
    distance entre les yeux. Cette quantité est proche de 0 pour un visage de
    face et varie quand la tête tourne : une photo plane déplacée ou inclinée
    conserve, elle, la géométrie interne du visage.
    """
    if len(landmarks) < 5:
        raise ValueError("Cinq points de repère sont nécessaires.")
    eye_right, eye_left, nose, mouth_right, mouth_left = landmarks[:5]
    eye_mid_x = (float(eye_right[0]) + float(eye_left[0])) / 2.0
    eye_mid_y = (float(eye_right[1]) + float(eye_left[1])) / 2.0
    mouth_mid_x = (float(mouth_right[0]) + float(mouth_left[0])) / 2.0
    mouth_mid_y = (float(mouth_right[1]) + float(mouth_left[1])) / 2.0
    eye_distance = float(np.hypot(float(eye_left[0]) - float(eye_right[0]),
                                  float(eye_left[1]) - float(eye_right[1])))
    if eye_distance < 1e-6:
        return 0.0
    # Le nez se situe à environ 55 % du chemin vertical entre les yeux et la bouche.
    mid_x = eye_mid_x + 0.55 * (mouth_mid_x - eye_mid_x)
    mid_y = eye_mid_y + 0.55 * (mouth_mid_y - eye_mid_y)
    # Déplacement du nez perpendiculairement à l'axe yeux-bouche : c'est lui
    # qui varie quand la tête tourne (le plan du visage s'incline), tandis
    # qu'une simple rotation de l'image est éliminée par la projection.
    dx = float(nose[0]) - mid_x
    dy = float(nose[1]) - mid_y
    axis_x = mouth_mid_x - eye_mid_x
    axis_y = mouth_mid_y - eye_mid_y
    axis_length = float(np.hypot(axis_x, axis_y)) or 1.0
    unit_x, unit_y = axis_x / axis_length, axis_y / axis_length
    perpendicular = -dx * unit_y + dy * unit_x
    return float(perpendicular / eye_distance)


def face_sharpness(image: np.ndarray | None) -> float:
    """Netteté d'une image (variance du Laplacien) ; 0 pour une image vide."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return 0.0
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@dataclass(frozen=True)
class FaceQuality:
    """Résultat du contrôle de qualité d'un visage capturé ou détecté."""

    ok: bool
    code: str  # ready, too_small, low_score, not_frontal, blurry
    message: str
    face_size: int = 0
    sharpness: float = 0.0
    yaw_ratio: float = 0.0


def _front_face_quality(
    frame: np.ndarray,
    detection: Detection,
    config: RecognitionConfig,
    *,
    for_enrollment: bool,
) -> FaceQuality:
    x, y, w, h = detection.box
    face_size = int(min(w, h))
    limit = config.enrollment_min_face_size if for_enrollment else config.min_face_size
    yaw = 0.0
    if len(detection.landmarks) >= 5:
        try:
            yaw = landmark_metrics(detection.landmarks)
        except ValueError:
            yaw = 0.0
    height, width = frame.shape[:2]
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(width, int(x + w))
    y1 = min(height, int(y + h))
    region = frame[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else None
    sharpness = face_sharpness(region)
    base = dict(face_size=face_size, sharpness=sharpness, yaw_ratio=yaw)

    if face_size < limit:
        return FaceQuality(
            False, "too_small",
            f"Visage trop petit — rapprochez-vous de la caméra (minimum {limit} px).",
            **base,
        )
    if for_enrollment and detection.score < config.min_detection_score:
        return FaceQuality(
            False, "low_score",
            "Visage mal détecté — améliorez l'éclairage et regardez la caméra.",
            **base,
        )
    if for_enrollment and abs(yaw) > config.max_yaw_ratio:
        return FaceQuality(
            False, "not_frontal",
            "Tournez-vous face à la caméra, le visage bien dégagé.",
            **base,
        )
    if sharpness < config.min_sharpness:
        return FaceQuality(
            False, "blurry",
            "Image floue — stabilisez la caméra et restez immobile.",
            **base,
        )
    return FaceQuality(
        True, "ready", "Visage détecté — prêt pour la capture.", **base,
    )


def assess_face_quality(
    frame: np.ndarray,
    detection: Detection,
    config: RecognitionConfig | None = None,
    *,
    for_enrollment: bool = True,
) -> FaceQuality:
    """Vérifie qu'un visage est assez grand, net, détecté et de face."""
    return _front_face_quality(
        frame, detection, config or RecognitionConfig(), for_enrollment=for_enrollment
    )


def face_crop(
    frame: np.ndarray,
    box: Sequence[float],
    *,
    padding: float = 0.35,
    size: int = 320,
) -> np.ndarray:
    """Découpe un carré autour du visage (avec marge) pour la photo de référence."""
    x, y, w, h = (float(v) for v in box[:4])
    height, width = frame.shape[:2]
    center_x, center_y = x + w / 2.0, y + h / 2.0
    side = max(w, h) * (1.0 + 2.0 * padding)
    half = side / 2.0
    x0 = max(0, int(round(center_x - half)))
    y0 = max(0, int(round(center_y - half)))
    x1 = min(width, int(round(center_x + half)))
    y1 = min(height, int(round(center_y + half)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Rectangle de visage invalide.")
    crop = frame[y0:y1, x0:x1]
    crop_h, crop_w = crop.shape[:2]
    square = max(crop_h, crop_w)
    if crop_h != square or crop_w != square:
        top = (square - crop_h) // 2
        bottom = square - crop_h - top
        left = (square - crop_w) // 2
        right = square - crop_w - left
        crop = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    interpolation = cv2.INTER_AREA if square >= size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interpolation)


# -- descripteurs et correspondance -------------------------------------------
def build_face_row(detection: Detection) -> np.ndarray:
    """Ligne au format attendu par `FaceRecognizerSF.alignCrop` (1 × 15)."""
    if len(detection.landmarks) < 5:
        raise ValueError("Cinq points de repère sont nécessaires pour aligner le visage.")
    values: list[float] = [float(v) for v in detection.box[:4]]
    for index in range(5):
        values.extend((float(detection.landmarks[index][0]), float(detection.landmarks[index][1])))
    values.append(float(detection.score))
    return np.asarray([values], dtype=np.float32)


class FaceEmbedder:
    """Aligne un visage avec SFace et calcule son descripteur normalisé."""

    def __init__(self, model_file: str | Path | None = None) -> None:
        if not hasattr(cv2, "FaceRecognizerSF"):
            raise RecognitionError(
                "Cette version d'OpenCV ne fournit pas FaceRecognizerSF "
                f"(version installée : {cv2.__version__}). Installez opencv-python < 5."
            )
        path = Path(model_file) if model_file is not None else sface_model_path()
        if not path.exists():
            raise FileNotFoundError(
                f"Modèle de reconnaissance SFace introuvable : {path}\n"
                "Lancez  python tools/fetch_models.py  pour le télécharger."
            )
        self.path = path
        self._recognizer = cv2.FaceRecognizerSF.create(str(path), "")

    def align(self, frame: np.ndarray, detection: Detection) -> np.ndarray:
        aligned = self._recognizer.alignCrop(frame, build_face_row(detection))
        if aligned is None or not isinstance(aligned, np.ndarray) or aligned.size == 0:
            raise ValueError("Impossible d'aligner le visage détecté.")
        return aligned

    def embed_aligned(self, aligned: np.ndarray) -> np.ndarray:
        feature = self._recognizer.feature(aligned)
        if feature is None:
            raise ValueError("Descripteur facial impossible à calculer.")
        vector = np.asarray(feature, dtype=np.float32).reshape(-1)
        if vector.size < 16 or not np.all(np.isfinite(vector)):
            raise ValueError("Descripteur facial invalide.")
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-8:
            raise ValueError("Descripteur facial invalide (norme nulle).")
        return (vector / norm).astype(np.float32)

    def embed(self, frame: np.ndarray, detection: Detection) -> tuple[np.ndarray, np.ndarray]:
        aligned = self.align(frame, detection)
        return self.embed_aligned(aligned), aligned


@dataclass(frozen=True)
class MatchResult:
    """Résultat de la comparaison d'un visage aux personnes enregistrées."""

    person: Person | None  # rempli uniquement si la correspondance est acceptée
    best_person: Person | None
    score: float
    second_score: float
    margin: float
    accepted: bool
    reason: str  # "ok", "empty", "below_threshold", "ambiguous"


def match_embedding(
    query: object,
    people: Sequence[Person],
    threshold: float,
    margin: float,
) -> MatchResult:
    """Compare un descripteur à la galerie avec seuil et marge anti-confusion."""
    vector = normalize_embedding(query)
    scored: list[tuple[float, Person]] = []
    for person in people:
        if person.embedding is None or len(person.embedding) == 0:
            continue
        try:
            reference = normalize_embedding(person.embedding)
        except ValueError:
            continue
        scored.append((float(np.dot(vector, reference)), person))
    if not scored:
        return MatchResult(None, None, 0.0, 0.0, 0.0, False, "empty")

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_person = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else None
    margin_value = best_score - second_score if second_score is not None else best_score

    if best_score < threshold:
        return MatchResult(None, best_person, best_score, second_score or 0.0, margin_value,
                           False, "below_threshold")
    if second_score is not None and margin_value < margin:
        return MatchResult(None, best_person, best_score, second_score, margin_value,
                           False, "ambiguous")
    return MatchResult(best_person, best_person, best_score, second_score or 0.0, margin_value,
                       True, "ok")


def find_duplicate(
    query: object,
    people: Sequence[Person],
    threshold: float,
    *,
    exclude_id: int | None = None,
) -> tuple[Person, float] | None:
    """Recherche une personne déjà enregistrée avec un visage très proche."""
    vector = normalize_embedding(query)
    best: tuple[Person, float] | None = None
    for person in people:
        if exclude_id is not None and person.id == exclude_id:
            continue
        if person.embedding is None or len(person.embedding) == 0:
            continue
        try:
            reference = normalize_embedding(person.embedding)
        except ValueError:
            continue
        score = float(np.dot(vector, reference))
        if best is None or score > best[1]:
            best = (person, score)
    if best is not None and best[1] >= threshold:
        return best
    return None


class RecognitionEngine:
    """Assemble le détecteur YuNet et le descripteur SFace."""

    def __init__(self, detector: FaceDetector, embedder: FaceEmbedder) -> None:
        self.detector = detector
        self.embedder = embedder

    @classmethod
    def create(cls, detector_config: DetectorConfig | None = None) -> "RecognitionEngine":
        config = detector_config or DetectorConfig(
            kind="yunet", scale=1.0, max_side=1280, score_threshold=0.6, min_face_size=32,
        )
        detector = create_detector("yunet", config)
        return cls(detector, FaceEmbedder())

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return self.detector.detect(frame)

    def embed(self, frame: np.ndarray, detection: Detection) -> tuple[np.ndarray, np.ndarray]:
        return self.embedder.embed(frame, detection)

    def close(self) -> None:
        self.detector.close()


# -- vivacité -----------------------------------------------------------------
@dataclass(frozen=True)
class LivenessStatus:
    """État du contrôle de vivacité (heuristique anti-photo)."""

    state: str  # "pending", "passed", "failed", "disabled"
    message: str
    progress: float = 0.0


class LivenessTracker:
    """Contrôle de vivacité simple, sans modèle supplémentaire.

    Deux signaux sont combinés :

    1. **mouvement de la tête** : la pose de référence est mesurée sur quelques
       images, puis on attend un changement de lacet (le nez se décale par
       rapport à la ligne yeux-bouche). Une photo plane, même déplacée ou
       inclinée, conserve la géométrie interne du visage et ne produit pas ce
       décalage ;
    2. **netteté** : une image trop floue fait échouer la vérification.

    Limite assumée : il s'agit d'une heuristique, pas d'une preuve biométrique.
    Une vidéo d'un vrai visage rejouée sur un écran peut tromper ce contrôle ;
    pour un usage à forte sécurité, ajoutez un modèle anti-usurpation dédié.
    """

    def __init__(self, config: RecognitionConfig, clock: Callable[[], float] = time.monotonic) -> None:
        self.config = config
        self.clock = clock
        self._initial = self._disabled_status() if not config.liveness_enabled else LivenessStatus(
            "pending", "En attente d'un visage stable."
        )
        self._status = self._initial
        self._reset_internal()

    @staticmethod
    def _disabled_status() -> LivenessStatus:
        return LivenessStatus("disabled", "Vivacité désactivée.")

    def _reset_internal(self) -> None:
        self._started_at: float | None = None
        self._samples: list[float] = []
        self._baseline: float | None = None
        self._motion = 0
        self._result: LivenessStatus | None = None

    def reset(self) -> None:
        self._status = self._disabled_status() if not self.config.liveness_enabled else LivenessStatus(
            "pending", "En attente d'un visage stable."
        )
        self._reset_internal()

    @property
    def status(self) -> LivenessStatus:
        return self._status

    def update(
        self,
        landmarks: Sequence[Sequence[float]] | None,
        face_image: np.ndarray | None,
        now: float | None = None,
    ) -> LivenessStatus:
        if not self.config.liveness_enabled:
            self._status = self._disabled_status()
            return self._status
        if self._result is not None:
            return self._result
        if not landmarks or len(landmarks) < 5:
            self._status = LivenessStatus("pending", "Visage non analysé.")
            return self._status
        moment = self.clock() if now is None else float(now)
        yaw = landmark_metrics(landmarks)
        sharpness = face_sharpness(face_image)

        if self._started_at is None:
            self._started_at = moment
        if self._baseline is None:
            self._samples.append(yaw)
            if len(self._samples) < self.config.liveness_baseline_frames:
                self._status = LivenessStatus("pending", "Initialisation de la vérification…", 0.0)
                return self._status
            self._baseline = float(np.median(self._samples))
            self._status = LivenessStatus(
                "pending", "Tournez légèrement la tête à gauche ou à droite.", 0.0
            )
            return self._status

        delta = abs(yaw - self._baseline)
        progress = min(1.0, delta / self.config.liveness_yaw_delta)
        if delta >= self.config.liveness_yaw_delta and sharpness >= self.config.min_sharpness:
            self._motion += 1
        elif delta < self.config.liveness_yaw_delta:
            self._motion = 0
        if delta >= self.config.liveness_yaw_delta and self._motion >= self.config.liveness_motion_frames:
            self._result = LivenessStatus(
                "passed", "Vivacité confirmée (mouvement de la tête détecté).", 1.0
            )
            self._status = self._result
            return self._status

        elapsed = moment - self._started_at
        if elapsed > self.config.liveness_timeout:
            if sharpness < self.config.min_sharpness:
                message = "Vivacité non confirmée : image trop floue (photo ou support suspecté)."
            else:
                message = "Vivacité non confirmée : aucun mouvement de tête détecté (photo ou support suspecté)."
            self._result = LivenessStatus("failed", message, progress)
            self._status = self._result
            return self._status

        if sharpness < self.config.min_sharpness:
            message = "Image floue — stabilisez le visage face à la caméra."
        else:
            message = "Tournez légèrement la tête à gauche ou à droite."
        self._status = LivenessStatus("pending", message, progress)
        return self._status


# -- session de reconnaissance en temps réel ----------------------------------
@dataclass(frozen=True)
class RecognitionOutcome:
    """État complet publié par `RecognitionSession` pour une image."""

    frame: np.ndarray
    status: str
    message: str
    detail: str = ""
    person: Person | None = None
    score: float = 0.0
    second_score: float = 0.0
    margin: float = 0.0
    threshold: float = 0.0
    face_count: int = 0
    liveness: LivenessStatus = field(default_factory=LivenessStatus)
    can_validate: bool = False
    can_refuse: bool = False
    validated_at: str = ""
    last_validation: ValidationRecord | None = None
    fps: float = 0.0


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def draw_face_box(frame: np.ndarray, detection: Detection, text: str, color: tuple[int, int, int]) -> None:
    x, y, w, h = (int(round(v)) for v in detection.box)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2, cv2.LINE_AA)
    label = ascii_text(text)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.55, 1
    (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thickness)
    label_h = text_h + baseline + 10
    label_y = max(0, y - label_h - 2)
    if label_y == 0 and y - label_h - 2 < 0:
        label_y = min(max(0, y + 2), frame.shape[0] - label_h)
    cv2.rectangle(frame, (x, label_y), (x + text_w + 12, label_y + label_h), color, -1)
    cv2.putText(frame, label, (x + 6, label_y + text_h + 5), font, scale, DARK, thickness, cv2.LINE_AA)


def draw_banner(frame: np.ndarray, text: str, color: tuple[int, int, int]) -> None:
    label = ascii_text(text)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, 1)
    pad_x, pad_y = 12, 7
    width = text_w + 2 * pad_x + 6
    height = text_h + baseline + 2 * pad_y
    x, y = 12, 12
    x1, y1 = min(frame.shape[1], x + width), min(frame.shape[0], y + height)
    if x1 > x and y1 > y:
        region = frame[y:y1, x:x1]
        tint = np.empty_like(region)
        tint[:] = DARK
        cv2.addWeighted(tint, 0.72, region, 0.28, 0.0, region)
    cv2.rectangle(frame, (x, y), (x + 4, y1), color, -1)
    cv2.putText(frame, label, (x + pad_x + 4, y + pad_y + text_h), font, scale, WHITE, 1, cv2.LINE_AA)


class RecognitionSession:
    """Machine à états de la reconnaissance : stabilité, vivacité, validation.

    `process()` est appelé dans le fil de la caméra ; `validate_current()`,
    `refuse_current()`, `restart_liveness()` et `reset()` sont appelés par
    l'administrateur depuis l'interface. Toutes les méthodes sont protégées
    par un verrou.
    """

    def __init__(
        self,
        engine: RecognitionEngine,
        gallery_provider: Callable[[], Sequence[Person]],
        config: RecognitionConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.engine = engine
        self.gallery_provider = gallery_provider
        self.config = config or RecognitionConfig()
        self.clock = clock
        self._lock = threading.RLock()
        self._liveness = LivenessTracker(self.config, clock)
        self._fps = 0.0
        self._last_time: float | None = None
        self._clear_all()

    # -- état interne ---------------------------------------------------------
    def _clear_candidate(self) -> None:
        self._stable_id: int | None = None
        self._stable_count = 0
        self._stable_score = 0.0
        self._stable_person: Person | None = None
        self._validated_id: int | None = None
        self._validated_at = ""
        self._liveness.reset()

    def _clear_all(self) -> None:
        self._clear_candidate()
        self._absent = 0
        self._refused_id: int | None = None
        self._last_validation: ValidationRecord | None = None

    @property
    def liveness_status(self) -> LivenessStatus:
        return self._liveness.status

    # -- traitement d'une image ----------------------------------------------
    def process(self, frame: np.ndarray, now: float | None = None) -> RecognitionOutcome:
        with self._lock:
            return self._process(frame, now)

    def _update_fps(self, moment: float) -> None:
        if self._last_time is not None:
            delta = moment - self._last_time
            if delta > 1e-6:
                instant = 1.0 / delta
                self._fps = instant if self._fps == 0.0 else 0.85 * self._fps + 0.15 * instant
        self._last_time = moment

    def _outcome(
        self,
        annotated: np.ndarray,
        status: str,
        message: str,
        *,
        detail: str = "",
        person: Person | None = None,
        score: float = 0.0,
        second_score: float = 0.0,
        margin: float = 0.0,
        face_count: int = 0,
        can_validate: bool = False,
        can_refuse: bool = False,
    ) -> RecognitionOutcome:
        return RecognitionOutcome(
            frame=annotated,
            status=status,
            message=message,
            detail=detail,
            person=person,
            score=float(score),
            second_score=float(second_score),
            margin=float(margin),
            threshold=self.config.threshold,
            face_count=face_count,
            liveness=self._liveness.status,
            can_validate=can_validate,
            can_refuse=can_refuse,
            validated_at=self._validated_at,
            last_validation=self._last_validation,
            fps=self._fps,
        )

    def _process(self, frame: np.ndarray, now: float | None = None) -> RecognitionOutcome:
        moment = self.clock() if now is None else float(now)
        self._update_fps(moment)
        faces = sorted(self.engine.detect(frame) or [], key=lambda item: item.area, reverse=True)
        count = len(faces)
        annotated = frame.copy()

        if count == 0:
            self._absent += 1
            self._clear_candidate()
            if self._absent >= self.config.absent_reset_frames:
                self._refused_id = None
            message = "Aucun visage détecté — placez-vous devant la caméra."
            draw_banner(annotated, "Aucun visage detecte", BANNER_COLORS["no_face"])
            return self._outcome(annotated, "no_face", message, face_count=0)

        if count > 1:
            self._absent = 0
            self._clear_candidate()
            for index, face in enumerate(faces, start=1):
                draw_face_box(annotated, face, f"Visage {index}/{count}", AMBER)
            message = "Plusieurs visages détectés — une seule personne doit être face à la caméra."
            draw_banner(annotated, "Plusieurs visages - une seule personne a la fois", AMBER)
            return self._outcome(annotated, "multiple", message, face_count=count)

        self._absent = 0
        primary = faces[0]
        box = primary.box
        if min(box[2], box[3]) < self.config.min_face_size:
            self._clear_candidate()
            draw_face_box(annotated, primary, "Rapprochez-vous", AMBER)
            message = (
                "Visage trop petit — rapprochez-vous de la caméra "
                f"(minimum {self.config.min_face_size} px)."
            )
            draw_banner(annotated, "Rapprochez-vous de la camera", AMBER)
            return self._outcome(annotated, "too_small", message, face_count=1)

        try:
            embedding, aligned = self.engine.embed(frame, primary)
        except Exception:  # noqa: BLE001 - visage instable ou points incohérents
            self._clear_candidate()
            draw_face_box(annotated, primary, "Analyse impossible", AMBER)
            message = "Visage instable — restez face à la caméra."
            draw_banner(annotated, "Analyse impossible - restez stable", AMBER)
            return self._outcome(annotated, "analyzing", message, face_count=1)

        gallery = list(self.gallery_provider() or [])
        if not gallery:
            self._clear_candidate()
            draw_face_box(annotated, primary, "Aucune personne enregistree", AMBER)
            message = "Aucune personne enregistrée. Ajoutez d'abord une personne dans l'espace Enregistrement."
            draw_banner(annotated, "Aucune personne enregistree", AMBER)
            return self._outcome(annotated, "empty_gallery", message, face_count=1)

        match = match_embedding(embedding, gallery, self.config.threshold, self.config.margin)
        raw_person = match.person if match.accepted else None
        raw_id = raw_person.id if raw_person is not None else None

        if raw_id is None:
            self._clear_candidate()
            self._last_validation = None
            detail = ""
            if match.reason == "ambiguous":
                detail = "Correspondance incertaine : plusieurs profils sont trop proches."
            draw_face_box(annotated, primary, "Personne inconnue", RED)
            draw_banner(annotated, "Personne inconnue", RED)
            return self._outcome(
                annotated, "unknown", "Personne inconnue", detail=detail,
                score=match.score, second_score=match.second_score, margin=match.margin,
                face_count=1,
            )

        if raw_id == self._refused_id:
            self._clear_candidate()
            draw_face_box(annotated, primary, "Correspondance refusee", RED)
            draw_banner(annotated, "Correspondance refusee - non validee", RED)
            return self._outcome(
                annotated, "refused",
                "Correspondance refusée — cette personne n'est pas considérée comme identifiée.",
                score=match.score, second_score=match.second_score, margin=match.margin,
                face_count=1,
            )

        if raw_id == self._stable_id:
            self._stable_count += 1
            self._stable_score = 0.7 * self._stable_score + 0.3 * float(match.score)
            self._stable_person = raw_person
        else:
            if self._validated_id is not None and raw_id != self._validated_id:
                self._validated_id = None
                self._validated_at = ""
            self._stable_id = raw_id
            self._stable_count = 1
            self._stable_score = float(match.score)
            self._stable_person = raw_person
            self._liveness.reset()
            if self._last_validation is not None and self._last_validation.personne_id != raw_id:
                self._last_validation = None

        if self._stable_count < self.config.min_confirmations:
            draw_face_box(annotated, primary, "Analyse...", AMBER)
            draw_banner(annotated, "Analyse en cours - restez face a la camera", AMBER)
            return self._outcome(
                annotated, "analyzing",
                "Analyse en cours — maintenez votre visage face à la caméra.",
                score=self._stable_score, second_score=match.second_score, margin=match.margin,
                face_count=1,
            )

        person = self._stable_person
        assert person is not None
        liveness = self._liveness.update(primary.landmarks, aligned, moment)
        score = self._stable_score

        if self._validated_id == raw_id:
            draw_face_box(annotated, primary, f"VALIDE - {person.nom_complet} {score * 100:.0f}%", GREEN)
            draw_banner(annotated, f"Identite validee : {person.nom_complet}", GREEN)
            return self._outcome(
                annotated, "validated", f"Identité validée : {person.nom_complet}.",
                person=person, score=score, second_score=match.second_score, margin=match.margin,
                face_count=1, can_validate=False, can_refuse=True,
            )

        if liveness.state == "failed":
            message = "Vivacité non confirmée — validation impossible (photo ou support suspecté)."
            color = RED
            banner = "Vivacite non confirmee - validation impossible"
        elif liveness.state == "pending":
            message = "Correspondance trouvée — vérification de vivacité en cours."
            color = AMBER
            banner = "Correspondance - verifiez la vivacite"
        else:
            message = "Correspondance trouvée — validation manuelle requise."
            color = GREEN
            banner = "Correspondance - validation requise"
        can_validate = liveness.state in ("passed", "disabled")
        # Une nouvelle correspondance en attente de validation ne doit jamais
        # afficher la confirmation d'une validation précédente.
        if self._last_validation is not None and self._validated_id != raw_id:
            self._last_validation = None
        draw_face_box(annotated, primary, f"{person.nom_complet} {score * 100:.0f}%", color)
        draw_banner(annotated, banner, color)
        return self._outcome(
            annotated, "candidate", message,
            person=person, score=score, second_score=match.second_score, margin=match.margin,
            face_count=1, can_validate=can_validate, can_refuse=True,
        )

    # -- actions de l'administrateur -----------------------------------------
    def validate_current(
        self,
        persist: Callable[[ValidationRecord], ValidationRecord | None] | None = None,
    ) -> ValidationRecord | None:
        """Valide manuellement la correspondance stable affichée."""
        with self._lock:
            if (self._stable_id is None or self._stable_person is None
                    or self._stable_count < self.config.min_confirmations):
                return None
            if self._refused_id == self._stable_id or self._validated_id == self._stable_id:
                return None
            if self.config.liveness_enabled and self._liveness.status.state != "passed":
                return None
            record = ValidationRecord(
                personne_id=int(self._stable_id),
                resultat="valide",
                confiance=float(self._stable_score),
                date_heure=_now_iso(),
                nom_complet=self._stable_person.nom_complet,
            )
            saved = record
            if persist is not None:
                outcome = persist(record)
                if isinstance(outcome, ValidationRecord):
                    saved = outcome
            self._validated_id = int(self._stable_id)
            self._validated_at = saved.date_heure
            self._last_validation = saved
            return saved

    def refuse_current(
        self,
        persist: Callable[[ValidationRecord], ValidationRecord | None] | None = None,
    ) -> ValidationRecord | None:
        """Refuse la correspondance affichée ; la personne ne sera plus proposée."""
        with self._lock:
            if (self._stable_id is None or self._stable_person is None
                    or self._stable_count < self.config.min_confirmations):
                return None
            if self._refused_id == self._stable_id or self._validated_id == self._stable_id:
                return None
            record = ValidationRecord(
                personne_id=int(self._stable_id),
                resultat="refuse",
                confiance=float(self._stable_score),
                date_heure=_now_iso(),
                nom_complet=self._stable_person.nom_complet,
            )
            saved = record
            if persist is not None:
                outcome = persist(record)
                if isinstance(outcome, ValidationRecord):
                    saved = outcome
            self._refused_id = int(self._stable_id)
            self._validated_id = None
            self._validated_at = ""
            self._last_validation = None
            return saved

    def restart_liveness(self) -> bool:
        """Relance le défi de vivacité pour la correspondance en cours."""
        with self._lock:
            if self._validated_id is not None or self._stable_id is None:
                return False
            self._liveness.reset()
            return True

    def reset(self) -> None:
        """Efface correspondance, validation et refus en cours."""
        with self._lock:
            self._clear_all()
