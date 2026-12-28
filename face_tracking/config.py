"""Paramètres centralisés du projet.

Tous les réglages sont regroupés ici sous forme de dataclasses immuables
(`frozen=True`). On peut donc les passer à n'importe quelle fonction sans
craindre qu'elle les modifie par erreur : pour changer une valeur on utilise
`dataclasses.replace(cfg, champ=valeur)`.

Les identifiants restent en anglais (standard dans le code), les commentaires,
les docstrings et les textes affichés à l'écran sont en français.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

# Racine du projet = dossier qui contient le paquet `face_tracking/`.
# Dans un exécutable PyInstaller, les ressources sont extraites dans `_MEIPASS`
# (lecture seule) : les fichiers produits vont donc à côté de l'exécutable.
FROZEN = bool(getattr(sys, "frozen", False))
if FROZEN:
    PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    _APP_DIR = Path(sys.executable).resolve().parent
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    _APP_DIR = PROJECT_ROOT
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = _APP_DIR / "output"
# Base SQLite et photos des personnes enregistrées : jamais dans le paquet
# PyInstaller (lecture seule), toujours dans un dossier inscriptible.
DATA_DIR = _APP_DIR / "data"


def data_dir() -> Path:
    """Dossier des données locales (surchargeable avec FACE_TRACKING_DATA_DIR)."""
    override = os.environ.get("FACE_TRACKING_DATA_DIR")
    return Path(override) if override else DATA_DIR

# Sources vidéo acceptées par `VideoSource`.
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


@dataclass(frozen=True)
class DetectorConfig:
    """Réglages du détecteur de visages."""

    kind: str = "yunet"  # "yunet" (réseau de neurones) ou "haar" (classique)
    scale: float = 1.0  # 1.0 = pleine résolution, 0.5 = deux fois plus rapide
    max_side: int = 1280  # réduit automatiquement les images plus grandes (0 = aucune limite)
    min_face_size: int = 24  # côté minimal d'un visage retenu, en pixels
    # YuNet (FaceDetectorYN) :
    score_threshold: float = 0.6  # confiance minimale pour garder une détection
    nms_threshold: float = 0.3  # suppression des rectangles qui se recouvrent
    top_k: int = 500
    # Haar Cascade :
    haar_scale_factor: float = 1.1
    haar_min_neighbors: int = 5
    haar_min_size: int = 30

    def __post_init__(self) -> None:
        if not 0.2 <= self.scale <= 1.0:
            raise ValueError("scale doit être compris entre 0.2 et 1.0")
        if self.max_side < 0:
            raise ValueError("max_side doit être positif ou nul (0 = pleine résolution)")
        if not 0.0 < self.score_threshold < 1.0:
            raise ValueError("score_threshold doit être compris entre 0 et 1")
        if not 0.0 <= self.nms_threshold <= 1.0:
            raise ValueError("nms_threshold doit être compris entre 0 et 1")
        if self.top_k < 1:
            raise ValueError("top_k doit valoir au moins 1")
        if self.haar_scale_factor <= 1.0:
            raise ValueError("haar_scale_factor doit être strictement supérieur à 1")
        if self.haar_min_neighbors < 1:
            raise ValueError("haar_min_neighbors doit valoir au moins 1")
        if self.haar_min_size < 8:
            raise ValueError("haar_min_size doit valoir au moins 8 pixels")
        if self.min_face_size < 8:
            raise ValueError("min_face_size doit valoir au moins 8 pixels")


@dataclass(frozen=True)
class TrackerConfig:
    """Réglages de l'association entre deux images successives."""

    max_distance_ratio: float = 0.10  # rayon accepté, en fraction de la diagonale
    max_size_ratio: float = 1.8  # deux tailles (aires) trop différentes ne s'apparient pas
    max_missed: int = 20  # images manquées avant d'oublier un identifiant
    min_hits: int = 2  # détections nécessaires avant d'afficher un identifiant
    velocity_smoothing: float = 0.45  # lissage de la vitesse estimée (0 = figée)
    box_smoothing: float = 0.35  # lissage du rectangle affiché
    trail_length: int = 28  # nombre de positions gardées pour la traînée

    def __post_init__(self) -> None:
        if self.max_distance_ratio <= 0:
            raise ValueError("max_distance_ratio doit être strictement positif")
        if self.max_size_ratio < 1.0:
            raise ValueError("max_size_ratio doit valoir au moins 1.0")
        if self.max_missed < 0:
            raise ValueError("max_missed doit être positif ou nul")
        if self.min_hits < 1:
            raise ValueError("min_hits doit valoir au moins 1")
        if self.trail_length < 1:
            raise ValueError("trail_length doit valoir au moins 1")
        for name in ("velocity_smoothing", "box_smoothing"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} doit être compris entre 0 et 1")


@dataclass(frozen=True)
class DisplayConfig:
    """Réglages de l'affichage (fenêtre, vidéo enregistrée, captures)."""

    show_trails: bool = True
    show_ids: bool = True
    show_confidence: bool = False
    show_landmarks: bool = False
    show_hud: bool = True
    show_help: bool = True
    mirror: bool = False  # miroir horizontal (confortable à la webcam)
    box_thickness: int = 2
    font_scale: float = 0.5
    label_min_width: int = 72  # sous cette largeur, le libellé est masqué (anti-surcharge)


@dataclass(frozen=True)
class RecognitionConfig:
    """Réglages de l'enregistrement et de la reconnaissance faciale.

    Les similarités sont des cosinus entre descripteurs SFace normalisés
    (compris entre -1 et 1). OpenCV recommande un seuil de 0,363 pour SFace ;
    par prudence, le seuil par défaut est un peu plus strict (0,40).
    """

    threshold: float = 0.40  # similarité minimale pour accepter une identité
    margin: float = 0.08  # écart minimal avec le 2e meilleur profil (anti-confusion)
    duplicate_threshold: float = 0.55  # au-delà, le visage est déjà enregistré
    min_face_size: int = 80  # côté minimal du visage pour reconnaître, en pixels
    enrollment_min_face_size: int = 110  # côté minimal pour enregistrer une photo
    min_detection_score: float = 0.70  # score YuNet minimal pour une capture
    min_sharpness: float = 15.0  # netteté minimale (variance du Laplacien)
    max_yaw_ratio: float = 0.35  # au-delà, le visage n'est pas considéré de face
    min_confirmations: int = 3  # images consécutives avant d'afficher une identité
    absent_reset_frames: int = 12  # images sans visage avant de réinitialiser
    liveness_enabled: bool = True
    liveness_timeout: float = 10.0  # secondes pour accomplir le défi de vivacité
    liveness_yaw_delta: float = 0.07  # variation angulaire minimale (proxy de lacet)
    liveness_baseline_frames: int = 3  # images pour estimer la pose de référence
    liveness_motion_frames: int = 2  # images consécutives au-delà du seuil
    camera_index: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold doit être compris entre 0 et 1")
        if not 0.0 <= self.margin <= 1.0:
            raise ValueError("margin doit être compris entre 0 et 1")
        if not 0.0 < self.duplicate_threshold <= 1.0:
            raise ValueError("duplicate_threshold doit être compris entre 0 et 1")
        if self.duplicate_threshold < self.threshold:
            raise ValueError("duplicate_threshold doit être supérieur ou égal à threshold")
        if self.min_face_size < 32:
            raise ValueError("min_face_size doit valoir au moins 32 pixels")
        if self.enrollment_min_face_size < self.min_face_size:
            raise ValueError("enrollment_min_face_size doit être supérieur ou égal à min_face_size")
        if not 0.0 < self.min_detection_score <= 1.0:
            raise ValueError("min_detection_score doit être compris entre 0 et 1")
        if self.min_sharpness < 0.0:
            raise ValueError("min_sharpness doit être positif ou nul")
        if self.max_yaw_ratio <= 0.0:
            raise ValueError("max_yaw_ratio doit être strictement positif")
        if self.min_confirmations < 1:
            raise ValueError("min_confirmations doit valoir au moins 1")
        if self.absent_reset_frames < 1:
            raise ValueError("absent_reset_frames doit valoir au moins 1")
        if self.liveness_timeout <= 0.0:
            raise ValueError("liveness_timeout doit être strictement positif")
        if self.liveness_yaw_delta <= 0.0:
            raise ValueError("liveness_yaw_delta doit être strictement positif")
        if self.liveness_baseline_frames < 1 or self.liveness_motion_frames < 1:
            raise ValueError("les compteurs de vivacité doivent valoir au moins 1")
        if self.camera_index < 0:
            raise ValueError("camera_index doit être positif ou nul")


@dataclass(frozen=True)
class AppConfig:
    """Configuration complète d'une exécution."""

    detector: DetectorConfig = DetectorConfig()
    tracker: TrackerConfig = TrackerConfig()
    display: DisplayConfig = DisplayConfig()

    def with_detector(self, **changes: object) -> "AppConfig":
        """Retourne une copie de la configuration avec un détecteur modifié."""
        from dataclasses import replace

        return replace(self, detector=replace(self.detector, **changes))

    def with_tracker(self, **changes: object) -> "AppConfig":
        """Retourne une copie de la configuration avec un suivi modifié."""
        from dataclasses import replace

        return replace(self, tracker=replace(self.tracker, **changes))

    def with_display(self, **changes: object) -> "AppConfig":
        """Retourne une copie de la configuration avec un affichage modifié."""
        from dataclasses import replace

        return replace(self, display=replace(self.display, **changes))
