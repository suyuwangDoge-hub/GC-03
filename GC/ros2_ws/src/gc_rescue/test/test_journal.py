import sys
from pathlib import Path
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gc_rescue.journal import MissionJournal


class JournalTests(unittest.TestCase):
    def test_committed_task_is_idempotent_and_next_id_advances(self):
        with tempfile.TemporaryDirectory() as folder:
            journal = MissionJournal(Path(folder) / "match.json", "match-001")
            task = {"id": 1, "mode": "A", "cargo_count": 1,
                    "cargo_counts": {"ordinary": 1}}
            journal.commit(task, "red", 2)
            journal.commit(task, "red", 2)
            self.assertTrue(journal.first_trip_done())
            self.assertEqual(journal.next_task_id(), 2)
            with self.assertRaisesRegex(ValueError, "DIFFERENT_RESULT"):
                journal.commit({**task, "cargo_count": 2}, "red", 2)

    def test_active_checkpoint_requires_manual_recovery_after_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "match.json"
            journal = MissionJournal(path, "match-002")
            journal.checkpoint("02", "VERIFY_PICK", "blue", 4,
                               {"id": 1, "mode": "A"}, False)
            recovered = MissionJournal(path, "match-002")
            self.assertTrue(recovered.recovery_required())
            with self.assertRaisesRegex(ValueError, "MISMATCH"):
                MissionJournal(path, "match-other")


if __name__ == "__main__":
    unittest.main()
