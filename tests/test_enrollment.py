"""Tests de l'enregistrement : analyse du flux et capture du visage."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_tracking.config import RecognitionConfig
from face_tracking.detectors import Detection
from face_tracking.enrollment import analyze_enrollment_frame, capture_face


def landmarks(nose_shift: float = 0.0, box: tuple[float, float, float, float] = (0, 0, 200, 200)):
    x, y, w, h = box
    return (
        (x + 0.35 * w, y + 0.35 * h),
        (x + 0.65 * w, y + 0.35 * h),
        (x + 0.50 * w + nose_shift * w, y + 0.60 * h),
        (x + 0.40 * w, y + 0.75 * h),
        (x + 0.60 * w, y + 0.75 * h),
    )


def face(box=(100, 100, 200, 200), *, nose_shift: float = 0.0, score: float = 0.9) -> Detection:
    return Detection(box=box, score=score, landmarks=landmarks(nose_shift, box))


def sharp_frame() -> np.ndarray:
    rng = np.random.default_rng(11)
    return rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)


class FakeDetector:
    def __init__(self, detections) -> None:
        self.detections = list(detections)

    def detect(self, _frame: np.ndarray):
        return list(self.detections)


class FakeEmbedder:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def embed(self, _frame: np.ndarray, _detection: Detection):
        self.calls += 1
        if self.fail:
            raise ValueError("descripteur impossible")
        vector = np.zeros(128, dtype=np.float32)
        vector[3] = 2.0
        return vector / np.linalg.norm(vector), np.zeros((112, 112, 3), dtype=np.uint8)


class EnrollmentAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = sharp_frame()

    def test_no_face(self) -> None:
        analysis = analyze_enrollment_frame(self.frame, FakeDetector([]))
        self.assertFalse(analysis.quality_ok)
        self.assertEqual(analysis.reason, "no_face")
        self.assertEqual(analysis.faces, 0)
        self.assertIsNone(analysis.detection)
        self.assertIsNot(analysis.annotated, self.frame)

    def test_multiple_faces(self) -> None:
        detector = FakeDetector([face((50, 50, 200, 200)), face((350, 80, 200, 200))])
        analysis = analyze_enrollment_frame(self.frame, detector)
        self.assertFalse(analysis.quality_ok)
        self.assertEqual(analysis.reason, "multiple")
        self.assertEqual(analysis.faces, 2)
        self.assertIsNone(analysis.detection)

    def test_ready_face(self) -> None:
        detection = face()
        analysis = analyze_enrollment_frame(self.frame, FakeDetector([detection]))
        self.assertTrue(analysis.quality_ok)
        self.assertEqual(analysis.reason, "ready")
        self.assertEqual(analysis.faces, 1)
        self.assertIs(analysis.detection, detection)

    def test_quality_failures_are_reported(self) -> None:
        cases = (
            ("too_small", face((100, 100, 60, 60)), self.frame),
            ("low_score", face(score=0.5), self.frame),
            ("not_frontal", face(nose_shift=0.3), self.frame),
            ("blurry", face(), np.zeros_like(self.frame)),
        )
        for reason, detection, frame in cases:
            with self.subTest(reason=reason):
                analysis = analyze_enrollment_frame(frame, FakeDetector([detection]))
                self.assertFalse(analysis.quality_ok)
                self.assertEqual(analysis.reason, reason)
                self.assertIsNotNone(analysis.detection)
                self.assertTrue(analysis.message)

    def test_largest_face_is_not_used_when_several_are_present(self) -> None:
        small = face((50, 50, 130, 130))
        large = face((300, 100, 240, 240))
        analysis = analyze_enrollment_frame(self.frame, FakeDetector([small, large]))
        self.assertEqual(analysis.reason, "multiple")


class CaptureFaceTests(unittest.TestCase):
    def test_capture_returns_photo_and_embedding(self) -> None:
        embedder = FakeEmbedder()
        captured = capture_face(sharp_frame(), face(), embedder)
        self.assertEqual(embedder.calls, 1)
        self.assertEqual(captured.photo.shape, (360, 360, 3))
        self.assertEqual(captured.photo.dtype, np.uint8)
        self.assertEqual(captured.embedding.shape, (128,))
        self.assertAlmostEqual(float(np.linalg.norm(captured.embedding)), 1.0, places=5)

    def test_capture_refuses_poor_quality_without_embedding(self) -> None:
        embedder = FakeEmbedder()
        with self.assertRaises(ValueError):
            capture_face(np.zeros((480, 640, 3), dtype=np.uint8), face(), embedder)
        self.assertEqual(embedder.calls, 0)

    def test_capture_propagates_embedding_error(self) -> None:
        with self.assertRaises(ValueError):
            capture_face(sharp_frame(), face(), FakeEmbedder(fail=True))

    def test_photo_size_is_configurable(self) -> None:
        captured = capture_face(sharp_frame(), face((20, 20, 200, 200)), FakeEmbedder(), photo_size=96)
        self.assertEqual(captured.photo.shape, (96, 96, 3))

    def test_default_config_is_used(self) -> None:
        config = RecognitionConfig(enrollment_min_face_size=200)
        small = face((100, 100, 150, 150))
        with self.assertRaises(ValueError):
            capture_face(sharp_frame(), small, FakeEmbedder(), config)
        captured = capture_face(sharp_frame(), face(), FakeEmbedder(), config)
        self.assertEqual(captured.photo.shape, (360, 360, 3))


if __name__ == "__main__":
    unittest.main()
