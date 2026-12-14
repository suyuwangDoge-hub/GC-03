import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gc_rescue.openmv import RESULT, Verifier, encode, newer_u16


class OpenMVTests(unittest.TestCase):
    def test_result_requires_task_match_and_stable_frames(self):
        verifier = Verifier(lambda raw: len(raw), stable_frames=2)
        verifier.request(7, "A", ("ordinary",), 1, 1, 1.0)
        body = {"type": "VERIFY_RESULT", "task_id": 7, "frame_seq": 1,
                "capture_time_ms": 100, "quality": "OK",
                "class_counts": {"ordinary": 1}, "class_confidence": {"ordinary": 0.9}}
        verifier.feed(encode(RESULT, 1, body), 1.1)
        self.assertEqual(verifier.snapshot(1.1).status, "UNKNOWN")
        body["frame_seq"] = 2
        body["capture_time_ms"] = 130
        verifier.feed(encode(RESULT, 2, body), 1.2)
        self.assertEqual(verifier.snapshot(1.2).status, "OK")
        body["task_id"] = 6
        body["frame_seq"] = 3
        verifier.feed(encode(RESULT, 3, body), 1.3)
        self.assertEqual(verifier.snapshot(1.3).status, "OK")
        self.assertEqual(verifier.decoder.errors, 1)

    def test_bad_quality_is_unknown_never_empty(self):
        verifier = Verifier(lambda raw: len(raw), stable_frames=1)
        verifier.request(1, "A", ("ordinary",), 1, 1, 0.0)
        body = {"type": "VERIFY_RESULT", "task_id": 1, "frame_seq": 1,
                "capture_time_ms": 1, "quality": "INVALID",
                "class_counts": {}, "class_confidence": {}}
        verifier.feed(encode(RESULT, 1, body), 0.1)
        self.assertEqual(verifier.snapshot(0.1).status, "UNKNOWN")

    def test_u16_sequence_wrap_is_supported(self):
        self.assertTrue(newer_u16(0, 65535))
        self.assertFalse(newer_u16(65535, 0))


if __name__ == "__main__":
    unittest.main()
