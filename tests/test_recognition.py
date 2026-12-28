"""Tests de la reconnaissance : qualité, correspondance, vivacité, session."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_tracking.config import RecognitionConfig
from face_tracking.database import Person, ValidationRecord
from face_tracking.detectors import Detection
from face_tracking.recognition import (
    FaceEmbedder,
    LivenessTracker,
    RecognitionSession,
    assess_face_quality,
    build_face_row,
    face_crop,
    face_sharpness,
    find_duplicate,
    landmark_metrics,
    match_embedding,
    missing_models_message,
    sface_available,
)


def basis(index: int = 0, size: int = 128) -> np.ndarray:
    vector = np.zeros(size, dtype=np.float32)
    vector[index] = 1.0
    return vector


def person(pid: int, embedding: np.ndarray, *, nom: str = "Martin", prenom: str = "Alice") -> Person:
    return Person(
        id=pid, nom=nom, prenom=prenom, cin=f"CIN{pid}",
        embedding=np.asarray(embedding, dtype=np.float32),
    )


def landmarks(nose_shift: float = 0.0, box: tuple[float, float, float, float] = (0, 0, 200, 200)):
    x, y, w, h = box
    return (
        (x + 0.35 * w, y + 0.35 * h),
        (x + 0.65 * w, y + 0.35 * h),
        (x + 0.50 * w + nose_shift * w, y + 0.60 * h),
        (x + 0.40 * w, y + 0.75 * h),
        (x + 0.60 * w, y + 0.75 * h),
    )


def sharp_image(width: int = 112, height: int = 112) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def face(box: tuple[float, float, float, float] = (100, 100, 200, 200),
         *, nose_shift: float = 0.0, score: float = 0.9) -> Detection:
    return Detection(box=box, score=score, landmarks=landmarks(nose_shift, box))


class FakeEngine:
    """Moteur déterministe : détections et descripteur imposés par le test."""

    def __init__(self, detections=None, embedding: np.ndarray | None = None) -> None:
        self.detections: list[Detection] = [face()] if detections is None else list(detections)
        self.embedding = basis(0) if embedding is None else np.asarray(embedding, dtype=np.float32)
        self.aligned = sharp_image()
        self.embed_error: Exception | None = None
        self.detect_calls = 0
        self.embed_calls = 0

    def detect(self, _frame: np.ndarray) -> list[Detection]:
        self.detect_calls += 1
        return list(self.detections)

    def embed(self, _frame: np.ndarray, _detection: Detection):
        self.embed_calls += 1
        if self.embed_error is not None:
            raise self.embed_error
        return np.asarray(self.embedding, dtype=np.float32), self.aligned


FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


class MatchTests(unittest.TestCase):
    def test_accepts_above_threshold_and_margin(self) -> None:
        alice = person(1, basis(0))
        bob = person(2, basis(1), nom="Bernard", prenom="Bob")
        result = match_embedding(basis(0), [alice, bob], threshold=0.40, margin=0.08)
        self.assertTrue(result.accepted)
        self.assertEqual(result.reason, "ok")
        self.assertEqual(result.person.id, alice.id)
        self.assertAlmostEqual(result.score, 1.0, places=5)
        self.assertAlmostEqual(result.second_score, 0.0, places=5)
        self.assertGreaterEqual(result.margin, 0.99)

    def test_below_threshold_hides_identity(self) -> None:
        candidate = 0.8 * basis(0) + 0.6 * basis(1)
        alice = person(1, candidate)
        result = match_embedding(basis(0), [alice], threshold=0.90, margin=0.08)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "below_threshold")
        self.assertIsNone(result.person)
        self.assertEqual(result.best_person.id, alice.id)
        self.assertAlmostEqual(result.score, 0.8, places=5)

        accepted = match_embedding(basis(0), [alice], threshold=0.40, margin=0.08)
        self.assertTrue(accepted.accepted)
        self.assertEqual(accepted.person.id, alice.id)

    def test_margin_rejects_ambiguous_match(self) -> None:
        alice = person(1, basis(0))
        bob = person(2, 0.93 * basis(0) + 0.367 * basis(1), nom="Bernard", prenom="Bob")
        result = match_embedding(basis(0), [alice, bob], threshold=0.40, margin=0.08)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "ambiguous")
        self.assertIsNone(result.person)
        self.assertEqual(result.best_person.id, alice.id)
        self.assertLess(result.margin, 0.08)

    def test_empty_gallery(self) -> None:
        result = match_embedding(basis(0), [], threshold=0.40, margin=0.08)
        self.assertEqual(result.reason, "empty")
        self.assertFalse(result.accepted)
        self.assertIsNone(result.person)
        self.assertIsNone(result.best_person)

    def test_find_duplicate_respects_threshold_and_exclusion(self) -> None:
        alice = person(1, basis(0))
        near = 0.8 * basis(0) + 0.6 * basis(1)
        duplicate = find_duplicate(near, [alice], threshold=0.55)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate[0].id, alice.id)
        self.assertAlmostEqual(duplicate[1], 0.8, places=5)
        self.assertIsNone(find_duplicate(near, [alice], threshold=0.55, exclude_id=alice.id))
        self.assertIsNone(find_duplicate(near, [alice], threshold=0.95))


class QualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = sharp_image(width=640, height=480)
        self.good = face((100, 100, 200, 200), score=0.9)

    def test_good_face_is_ready(self) -> None:
        quality = assess_face_quality(self.frame, self.good)
        self.assertTrue(quality.ok)
        self.assertEqual(quality.code, "ready")
        self.assertEqual(quality.face_size, 200)
        self.assertGreater(quality.sharpness, RecognitionConfig().min_sharpness)

    def test_small_face_is_rejected(self) -> None:
        quality = assess_face_quality(self.frame, face((100, 100, 60, 60)))
        self.assertFalse(quality.ok)
        self.assertEqual(quality.code, "too_small")

    def test_low_detection_score_is_rejected_only_for_enrollment(self) -> None:
        weak = face((100, 100, 200, 200), score=0.5)
        quality = assess_face_quality(self.frame, weak, for_enrollment=True)
        self.assertFalse(quality.ok)
        self.assertEqual(quality.code, "low_score")
        self.assertTrue(assess_face_quality(self.frame, weak, for_enrollment=False).ok)

    def test_side_pose_is_rejected(self) -> None:
        quality = assess_face_quality(self.frame, face((100, 100, 200, 200), nose_shift=0.30))
        self.assertFalse(quality.ok)
        self.assertEqual(quality.code, "not_frontal")

    def test_blurry_frame_is_rejected(self) -> None:
        blurry = np.zeros((480, 640, 3), dtype=np.uint8)
        quality = assess_face_quality(blurry, self.good)
        self.assertFalse(quality.ok)
        self.assertEqual(quality.code, "blurry")

    def test_geometry_helpers(self) -> None:
        shift = landmarks(0.2)
        yaw = landmark_metrics(shift)
        self.assertGreater(abs(yaw), abs(landmark_metrics(landmarks(0.0))))
        with self.assertRaises(ValueError):
            landmark_metrics(((0, 0), (1, 1)))
        self.assertEqual(face_sharpness(None), 0.0)
        self.assertEqual(face_sharpness(np.zeros((50, 50, 3), dtype=np.uint8)), 0.0)
        self.assertGreater(face_sharpness(sharp_image()), 10.0)

    def test_face_crop_is_square_and_handles_borders(self) -> None:
        crop = face_crop(self.frame, (10, 10, 200, 200), size=64)
        self.assertEqual(crop.shape, (64, 64, 3))
        edge = face_crop(self.frame, (0, 0, 200, 150), size=64)
        self.assertEqual(edge.shape, (64, 64, 3))
        with self.assertRaises(ValueError):
            face_crop(self.frame, (0, 0, 0, 0), size=64)

    def test_build_face_row(self) -> None:
        row = build_face_row(self.good)
        self.assertEqual(row.shape, (1, 15))
        self.assertEqual(row.dtype, np.float32)
        with self.assertRaises(ValueError):
            build_face_row(Detection(box=(0, 0, 10, 10), landmarks=((1, 1),)))


class LivenessTrackerTests(unittest.TestCase):
    @staticmethod
    def config(**changes: object) -> RecognitionConfig:
        base = dict(
            liveness_enabled=True,
            liveness_baseline_frames=2,
            liveness_motion_frames=2,
            liveness_yaw_delta=0.07,
            liveness_timeout=1.5,
            min_sharpness=10.0,
        )
        base.update(changes)
        return RecognitionConfig(**base)  # type: ignore[arg-type]

    def test_disabled(self) -> None:
        tracker = LivenessTracker(RecognitionConfig(liveness_enabled=False))
        self.assertEqual(tracker.status.state, "disabled")
        status = tracker.update(landmarks(), sharp_image(), now=0.0)
        self.assertEqual(status.state, "disabled")

    def test_motion_of_head_passes(self) -> None:
        tracker = LivenessTracker(self.config())
        face_image = sharp_image()
        self.assertEqual(tracker.update(landmarks(0.0), face_image, now=0.0).state, "pending")
        self.assertEqual(tracker.update(landmarks(0.0), face_image, now=0.1).state, "pending")
        pending = tracker.update(landmarks(0.12), face_image, now=0.2)
        self.assertEqual(pending.state, "pending")
        self.assertGreater(pending.progress, 0.0)
        passed = tracker.update(landmarks(0.12), face_image, now=0.3)
        self.assertEqual(passed.state, "passed")
        self.assertEqual(passed.progress, 1.0)
        self.assertEqual(tracker.update(landmarks(0.0), face_image, now=0.4).state, "passed")

        tracker.reset()
        self.assertEqual(tracker.status.state, "pending")
        first = tracker.update(landmarks(0.0), face_image, now=0.5)
        self.assertEqual(first.state, "pending")

    def test_no_motion_times_out(self) -> None:
        tracker = LivenessTracker(self.config())
        face_image = sharp_image()
        tracker.update(landmarks(0.0), face_image, now=0.0)
        tracker.update(landmarks(0.0), face_image, now=0.1)
        self.assertEqual(tracker.update(landmarks(0.0), face_image, now=0.2).state, "pending")
        failed = tracker.update(landmarks(0.0), face_image, now=1.7)
        self.assertEqual(failed.state, "failed")
        self.assertIn("aucun mouvement", failed.message)

    def test_blurred_image_fails(self) -> None:
        tracker = LivenessTracker(self.config())
        blurred = np.zeros((112, 112, 3), dtype=np.uint8)
        tracker.update(landmarks(0.0), blurred, now=0.0)
        tracker.update(landmarks(0.0), blurred, now=0.1)
        tracker.update(landmarks(0.12), blurred, now=0.2)
        tracker.update(landmarks(0.12), blurred, now=0.3)
        failed = tracker.update(landmarks(0.12), blurred, now=1.7)
        self.assertEqual(failed.state, "failed")
        self.assertIn("floue", failed.message)

    def test_missing_landmarks_pending(self) -> None:
        tracker = LivenessTracker(self.config())
        status = tracker.update(None, sharp_image(), now=0.0)
        self.assertEqual(status.state, "pending")
        self.assertIn("non analysé", status.message)


class RecognitionSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.alice = person(1, basis(0))
        self.bob = person(2, basis(1), nom="Bernard", prenom="Bob")
        self.gallery = lambda: [self.alice, self.bob]
        self.engine = FakeEngine([face()], basis(0))

    @staticmethod
    def config(**changes: object) -> RecognitionConfig:
        base = dict(liveness_enabled=False)
        base.update(changes)
        return RecognitionConfig(**base)  # type: ignore[arg-type]

    def test_identity_requires_consecutive_confirmations(self) -> None:
        session = RecognitionSession(self.engine, self.gallery, self.config(min_confirmations=3))
        for _ in range(2):
            outcome = session.process(FRAME)
            self.assertEqual(outcome.status, "analyzing")
            self.assertIsNone(outcome.person)
            self.assertFalse(outcome.can_validate)
            self.assertFalse(outcome.can_refuse)
            self.assertIsNone(session.validate_current())
        outcome = session.process(FRAME)
        self.assertEqual(outcome.status, "candidate")
        self.assertIsNotNone(outcome.person)
        self.assertEqual(outcome.person.id, self.alice.id)
        self.assertTrue(outcome.can_validate)
        self.assertTrue(outcome.can_refuse)
        self.assertAlmostEqual(outcome.score, 1.0, places=5)
        self.assertEqual(outcome.threshold, 0.40)
        self.assertEqual(outcome.face_count, 1)

    def test_unknown_never_exposes_identity(self) -> None:
        self.engine.embedding = basis(5)
        session = RecognitionSession(self.engine, self.gallery, self.config(min_confirmations=2))
        for _ in range(4):
            outcome = session.process(FRAME)
            self.assertEqual(outcome.status, "unknown")
            self.assertIsNone(outcome.person)
            self.assertFalse(outcome.can_validate)
            self.assertFalse(outcome.can_refuse)
            self.assertEqual(outcome.message, "Personne inconnue")
            self.assertEqual(outcome.detail, "")
            self.assertNotIn("Alice", outcome.message)

    def test_identity_is_cleared_as_soon_as_unknown_returns(self) -> None:
        session = RecognitionSession(self.engine, self.gallery, self.config(min_confirmations=2))
        session.process(FRAME)
        self.assertEqual(session.process(FRAME).status, "candidate")
        self.engine.embedding = basis(5)
        outcome = session.process(FRAME)
        self.assertEqual(outcome.status, "unknown")
        self.assertIsNone(outcome.person)

    def test_ambiguous_match_is_unknown(self) -> None:
        self.alice = person(1, basis(0))
        self.bob = person(2, 0.93 * basis(0) + 0.367 * basis(1), nom="Bernard", prenom="Bob")
        session = RecognitionSession(self.engine, lambda: [self.alice, self.bob],
                                     self.config(min_confirmations=2))
        session.process(FRAME)
        outcome = session.process(FRAME)
        self.assertEqual(outcome.status, "unknown")
        self.assertIsNone(outcome.person)
        self.assertIn("incertaine", outcome.detail)

    def test_empty_gallery_multiple_and_too_small(self) -> None:
        empty = RecognitionSession(self.engine, lambda: [], self.config(min_confirmations=1))
        outcome = empty.process(FRAME)
        self.assertEqual(outcome.status, "empty_gallery")
        self.assertIsNone(outcome.person)
        self.assertIn("Aucune personne enregistrée", outcome.message)

        two = FakeEngine([face(), face((400, 100, 150, 150))], basis(0))
        multiple = RecognitionSession(two, self.gallery, self.config(min_confirmations=1))
        outcome = multiple.process(FRAME)
        self.assertEqual(outcome.status, "multiple")
        self.assertIsNone(outcome.person)
        self.assertEqual(outcome.face_count, 2)

        tiny = FakeEngine([face((100, 100, 60, 60))], basis(0))
        small = RecognitionSession(tiny, self.gallery, self.config(min_confirmations=1))
        outcome = small.process(FRAME)
        self.assertEqual(outcome.status, "too_small")
        self.assertIsNone(outcome.person)

    def test_no_face_and_embedding_failure_are_handled(self) -> None:
        self.engine.detections = []
        session = RecognitionSession(self.engine, self.gallery, self.config(min_confirmations=1))
        self.assertEqual(session.process(FRAME).status, "no_face")

        self.engine.detections = [face()]
        self.engine.embed_error = RuntimeError("visage instable")
        outcome = session.process(FRAME)
        self.assertEqual(outcome.status, "analyzing")
        self.assertIsNone(outcome.person)
        self.assertIn("instable", outcome.message)

    def test_manual_validation_is_persisted_once(self) -> None:
        session = RecognitionSession(self.engine, self.gallery, self.config(min_confirmations=2))
        session.process(FRAME)
        session.process(FRAME)
        persisted: list[ValidationRecord] = []

        def persist(record: ValidationRecord) -> ValidationRecord:
            persisted.append(record)
            return record

        record = session.validate_current(persist=persist)
        self.assertIsNotNone(record)
        self.assertEqual(record.resultat, "valide")
        self.assertEqual(record.personne_id, self.alice.id)
        self.assertEqual(record.nom_complet, "Alice Martin")
        self.assertAlmostEqual(record.confiance, 1.0, places=5)
        self.assertEqual(len(persisted), 1)
        self.assertIsNone(session.validate_current(persist=persist))
        self.assertIsNone(session.refuse_current(persist=persist))
        self.assertEqual(len(persisted), 1)

        outcome = session.process(FRAME)
        self.assertEqual(outcome.status, "validated")
        self.assertEqual(outcome.person.id, self.alice.id)
        self.assertEqual(outcome.validated_at, record.date_heure)
        self.assertEqual(outcome.last_validation, record)
        self.assertFalse(outcome.can_validate)
        self.assertIsNone(session.validate_current(persist=persist))

        session.reset()
        outcome = session.process(FRAME)
        self.assertEqual(outcome.status, "analyzing")
        self.assertIsNone(outcome.person)
        self.assertIsNone(outcome.last_validation)

    def test_refusal_hides_identity_and_resets_after_absence(self) -> None:
        cfg = self.config(min_confirmations=2, absent_reset_frames=3)
        session = RecognitionSession(self.engine, self.gallery, cfg)
        session.process(FRAME)
        session.process(FRAME)
        persisted: list[ValidationRecord] = []
        record = session.refuse_current(persist=persisted.append)  # type: ignore[arg-type]
        self.assertIsNotNone(record)
        self.assertEqual(record.resultat, "refuse")
        self.assertEqual(len(persisted), 1)

        outcome = session.process(FRAME)
        self.assertEqual(outcome.status, "refused")
        self.assertIsNone(outcome.person)
        self.assertIsNone(outcome.last_validation)
        self.assertFalse(outcome.can_validate)
        self.assertIsNone(session.validate_current())
        self.assertEqual(session.process(FRAME).status, "refused")

        self.engine.detections = []
        for _ in range(3):
            self.assertEqual(session.process(FRAME).status, "no_face")
        self.engine.detections = [face()]
        self.assertEqual(session.process(FRAME).status, "analyzing")
        outcome = session.process(FRAME)
        self.assertEqual(outcome.status, "candidate")
        self.assertEqual(outcome.person.id, self.alice.id)

    def test_validation_is_blocked_until_liveness_passes(self) -> None:
        cfg = self.config(
            min_confirmations=2,
            liveness_enabled=True,
            liveness_baseline_frames=2,
            liveness_motion_frames=2,
            liveness_yaw_delta=0.07,
            liveness_timeout=10.0,
            min_sharpness=10.0,
        )
        session = RecognitionSession(self.engine, self.gallery, cfg)
        self.assertEqual(session.process(FRAME, now=0.0).status, "analyzing")
        outcome = session.process(FRAME, now=0.1)
        self.assertEqual(outcome.status, "candidate")
        self.assertEqual(outcome.liveness.state, "pending")
        self.assertFalse(outcome.can_validate)
        self.assertIsNone(session.validate_current())

        outcome = session.process(FRAME, now=0.2)
        self.assertEqual(outcome.liveness.state, "pending")
        self.assertIsNone(session.validate_current())

        self.engine.detections = [face(nose_shift=0.12)]
        outcome = session.process(FRAME, now=0.3)
        self.assertEqual(outcome.liveness.state, "pending")
        self.assertFalse(outcome.can_validate)
        outcome = session.process(FRAME, now=0.4)
        self.assertEqual(outcome.liveness.state, "passed")
        self.assertTrue(outcome.can_validate)
        record = session.validate_current()
        self.assertIsNotNone(record)
        self.assertEqual(record.personne_id, self.alice.id)

    def test_restart_liveness_allows_new_challenge(self) -> None:
        cfg = self.config(
            min_confirmations=2,
            liveness_enabled=True,
            liveness_baseline_frames=2,
            liveness_motion_frames=2,
            liveness_timeout=1.0,
            min_sharpness=10.0,
        )
        session = RecognitionSession(self.engine, self.gallery, cfg)
        session.process(FRAME, now=0.0)
        session.process(FRAME, now=0.1)
        session.process(FRAME, now=0.2)
        failed = session.process(FRAME, now=2.0)
        self.assertEqual(failed.liveness.state, "failed")
        self.assertFalse(failed.can_validate)
        self.assertTrue(session.restart_liveness())
        self.assertEqual(session.liveness_status.state, "pending")
        outcome = session.process(FRAME, now=2.1)
        self.assertEqual(outcome.status, "candidate")
        self.assertEqual(outcome.liveness.state, "pending")
        self.assertTrue(session.restart_liveness())


@unittest.skipUnless(sface_available(), "modèle SFace ou FaceRecognizerSF indisponible")
class SfaceModelTests(unittest.TestCase):
    def test_real_model_produces_normalized_embedding(self) -> None:
        embedder = FaceEmbedder()
        aligned = sharp_image()
        vector = embedder.embed_aligned(aligned)
        self.assertEqual(vector.shape, (128,))
        self.assertEqual(vector.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=5)
        second = embedder.embed_aligned(aligned)
        np.testing.assert_allclose(vector, second, atol=1e-5)

    def test_missing_model_file_is_reported(self) -> None:
        with self.assertRaises(FileNotFoundError):
            FaceEmbedder(model_file="modele_sface_absent_12345.onnx")

    def test_models_message(self) -> None:
        self.assertIsNone(missing_models_message())


if __name__ == "__main__":
    unittest.main()
