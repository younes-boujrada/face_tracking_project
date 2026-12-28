"""Logique d'enregistrement : analyse du flux caméra et capture du visage.

Ces fonctions sont exécutées dans le fil de la caméra (aucun appel Tkinter) :

* `analyze_enrollment_frame` annote l'aperçu et indique si le visage est prêt ;
* `capture_face` vérifie la qualité, aligne le visage, calcule le descripteur
  SFace et produit la photo de référence (carré autour du visage).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RecognitionConfig
from .detectors import Detection, FaceDetector
from .recognition import (
    AMBER,
    GRAY,
    GREEN,
    FaceEmbedder,
    assess_face_quality,
    draw_banner,
    draw_face_box,
    face_crop,
)

_BANNER_BY_REASON = {
    "too_small": "Rapprochez-vous de la camera",
    "low_score": "Ameliorez l'eclairage - regardez la camera",
    "not_frontal": "Tournez-vous face a la camera",
    "blurry": "Image floue - restez immobile",
}


@dataclass(frozen=True)
class EnrollmentAnalysis:
    """Résultat de l'analyse d'une image pour l'enregistrement."""

    annotated: np.ndarray
    faces: int
    quality_ok: bool
    reason: str  # ready, no_face, multiple, too_small, low_score, not_frontal, blurry
    message: str
    detection: Detection | None = None


@dataclass(frozen=True)
class CapturedFace:
    """Photo de référence et descripteur associé, prêts à être enregistrés."""

    photo: np.ndarray
    embedding: np.ndarray


def analyze_enrollment_frame(
    frame: np.ndarray,
    detector: FaceDetector,
    config: RecognitionConfig | None = None,
) -> EnrollmentAnalysis:
    """Vérifie qu'un seul visage, assez grand, net et de face, est présent."""
    cfg = config or RecognitionConfig()
    faces = sorted(detector.detect(frame) or [], key=lambda item: item.area, reverse=True)
    annotated = frame.copy()

    if not faces:
        message = "Aucun visage détecté — placez votre visage devant la caméra."
        draw_banner(annotated, "Aucun visage detecte - placez votre visage devant la camera", GRAY)
        return EnrollmentAnalysis(annotated, 0, False, "no_face", message, None)

    if len(faces) > 1:
        for index, face in enumerate(faces, start=1):
            draw_face_box(annotated, face, f"Visage {index}/{len(faces)}", AMBER)
        message = "Plusieurs visages détectés — une seule personne doit être visible."
        draw_banner(annotated, "Plusieurs visages - une seule personne a la fois", AMBER)
        return EnrollmentAnalysis(annotated, len(faces), False, "multiple", message, None)

    face = faces[0]
    quality = assess_face_quality(frame, face, cfg, for_enrollment=True)
    if quality.ok:
        draw_face_box(annotated, face, "Pret pour la capture", GREEN)
        draw_banner(annotated, "Visage detecte - pret pour la capture", GREEN)
        return EnrollmentAnalysis(annotated, 1, True, "ready", quality.message, face)

    draw_face_box(annotated, face, "Qualite insuffisante", AMBER)
    draw_banner(annotated, _BANNER_BY_REASON.get(quality.code, "Qualite insuffisante"), AMBER)
    return EnrollmentAnalysis(annotated, 1, False, quality.code, quality.message, face)


def capture_face(
    frame: np.ndarray,
    detection: Detection,
    embedder: FaceEmbedder,
    config: RecognitionConfig | None = None,
    *,
    photo_size: int = 360,
) -> CapturedFace:
    """Contrôle le visage puis produit la photo de référence et le descripteur."""
    cfg = config or RecognitionConfig()
    quality = assess_face_quality(frame, detection, cfg, for_enrollment=True)
    if not quality.ok:
        raise ValueError(quality.message)
    embedding, _aligned = embedder.embed(frame, detection)
    photo = face_crop(frame, detection.box, padding=0.35, size=photo_size)
    return CapturedFace(photo=photo, embedding=embedding)
