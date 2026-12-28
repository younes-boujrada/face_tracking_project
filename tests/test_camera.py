"""Tests du fil de capture caméra : image fixe, miroir, erreurs, aperçu."""
from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_tracking.camera import CameraWorker, fit_preview
from face_tracking.fileio import write_image
from face_tracking.video import VideoSource


def wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def drain(queue_obj) -> list:
    items = []
    while True:
        try:
            items.append(queue_obj.get_nowait())
        except Exception:  # queue.Empty
            return items


class FitPreviewTests(unittest.TestCase):
    def test_reduces_without_changing_ratio(self) -> None:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        preview = fit_preview(frame, 640, 480)
        height, width = preview.shape[:2]
        self.assertLessEqual(width, 640)
        self.assertLessEqual(height, 480)
        self.assertAlmostEqual(width / height, 1920 / 1080, places=2)

    def test_never_enlarges(self) -> None:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        self.assertIs(fit_preview(frame, 640, 480), frame)

    def test_uses_reasonable_minimum_sizes(self) -> None:
        frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
        preview = fit_preview(frame, 10, 10)
        self.assertLessEqual(max(preview.shape[:2]), 160)


class CameraWorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self._tmp.name)
        self.image = np.zeros((240, 320, 3), dtype=np.uint8)
        self.image[:, :160] = (10, 20, 30)
        self.image[:, 160:] = (200, 100, 50)
        self.path = self.folder / "source.jpg"
        self.assertTrue(write_image(self.path, self.image))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_image_source_produces_preview_result_and_messages(self) -> None:
        worker = CameraWorker(str(self.path), lambda frame, index: (frame, {"index": index}))
        worker.set_preview_size(160, 120)
        self.assertTrue(worker.start())
        self.assertTrue(wait_for(lambda: not worker.message_queue.empty() and not worker.frame_queue.empty()))
        self.assertTrue(wait_for(lambda: not worker.is_running, timeout=2.0))

        messages = drain(worker.message_queue)
        kinds = [kind for kind, _payload in messages]
        self.assertIn("opened", kinds)
        self.assertIn("stopped", kinds)
        opened = dict(messages)["opened"]
        self.assertIn("320x240", opened)

        frames = drain(worker.frame_queue)
        self.assertTrue(frames)
        ppm, result = frames[0]
        self.assertTrue(ppm.startswith(b"P6"))
        self.assertEqual(result["index"], 1)
        self.assertEqual(result["frame_index"], 1)
        self.assertIn("fps", result)
        self.assertIsNone(worker.latest())

    def test_mirror_flips_frame_before_processing(self) -> None:
        captured: list[np.ndarray] = []
        worker = CameraWorker(
            str(self.path),
            lambda frame, _index: (captured.append(frame.copy()) or frame, {}),
            mirror=True,
        )
        worker.start()
        self.assertTrue(wait_for(lambda: len(captured) == 1))
        worker.stop()
        source = VideoSource(str(self.path))
        try:
            ok, decoded = source.read()
            self.assertTrue(ok)
            expected = cv2.flip(decoded, 1)
        finally:
            source.release()
        np.testing.assert_array_equal(captured[0], expected)
        self.assertFalse(np.array_equal(captured[0], decoded))

    def test_missing_source_reports_error(self) -> None:
        worker = CameraWorker(str(self.folder / "absent_12345.jpg"))
        worker.start()
        self.assertTrue(wait_for(lambda: not worker.message_queue.empty()))
        self.assertTrue(wait_for(lambda: not worker.is_running, timeout=2.0))
        messages = drain(worker.message_queue)
        kinds = [kind for kind, _payload in messages]
        self.assertIn("error", kinds)
        self.assertNotIn("opened", kinds)
        error_text = dict(messages)["error"]
        self.assertTrue(error_text)

    def test_processor_exception_is_reported(self) -> None:
        def broken(_frame, _index):
            raise RuntimeError("traitement impossible")

        worker = CameraWorker(str(self.path), broken)
        worker.start()
        self.assertTrue(wait_for(lambda: not worker.message_queue.empty()))
        messages = drain(worker.message_queue)
        self.assertIn(("error", "traitement impossible"), messages)
        self.assertTrue(wait_for(lambda: not worker.is_running, timeout=2.0))

    def test_start_clears_queues_and_stop_is_safe_when_idle(self) -> None:
        worker = CameraWorker(str(self.path))
        worker.stop()  # aucun fil actif : ne doit pas lever
        worker.message_queue.put(("error", "ancien"))
        worker.start()
        self.assertTrue(wait_for(lambda: not worker.is_running, timeout=2.0))
        messages = drain(worker.message_queue)
        self.assertNotIn(("error", "ancien"), messages)
        self.assertIn("stopped", [kind for kind, _payload in messages])


if __name__ == "__main__":
    unittest.main()
