"""Current AA55 fixed chassis frames and extended action/status transactions.

The historical test filename is retained for existing test-discovery commands.
"""
import sys
from pathlib import Path
import struct
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gc_rescue.protocol import (
    ACTION_ACK, ACTION_CANCEL, ACTION_CANCEL_ACK, ACTION_DONE, ACTION_FAILED,
    ACTION_STARTED, GRIP, LEGACY_STOP, LEGACY_VELOCITY, Link, MAGIC, Message, STATUS,
    STATUS_HOST_ACTIVE, STATUS_STOPPED, STATUS_STRUCT, Framer, crc8, encode,
    encode_stop, encode_velocity,
)


class ProtocolTests(unittest.TestCase):
    def link(self, **options):
        writes = []
        link = Link(lambda raw: writes.append(raw) or len(raw), **options)
        return link, writes

    def feedback(self, pending, kind, payload=b""):
        return Message(kind, pending.message.sequence_id, pending.message.action_id, payload)

    def test_fixed_and_extended_aa55_frames_share_stream_and_survive_chunking(self):
        velocity = encode_velocity(125, -40, 80)
        action = Message(ACTION_DONE, 9, 12, b"")
        decoder = Framer()
        self.assertEqual(MAGIC, b"\xaa\x55")
        self.assertEqual(decoder.feed(b"\x00\xc3\x3c" + velocity[:1], 0.), [])
        received = decoder.feed(velocity[1:] + encode(action) + encode_stop(), .01)
        self.assertEqual(received, [
            Message(LEGACY_VELOCITY, 0, 0, struct.pack("<hhh", 125, -40, 80)),
            action, Message(LEGACY_STOP, 0, 0, b""),
        ])
        extended = encode(Message(ACTION_ACK, 3, 7, b"\x01\x00\x00"))
        self.assertEqual(decoder.feed(extended[:5], .02), [])
        self.assertEqual(decoder.feed(extended[5:], .03),
                         [Message(ACTION_ACK, 3, 7, b"\x01\x00\x00")])

    def test_current_legacy_status_crc_and_no_extended_action_completion(self):
        # This exact valid fixed frame is also observed on the current hardware.
        raw = b"\xaa\x55\x81\x02\x00\x4a"
        self.assertEqual(crc8(b"\x81\x02\x00"), 0x4a)
        link, _ = self.link()
        pending = link.request(GRIP, 1, 0.)
        link.poll(raw, .1)
        self.assertEqual(list(link.events), [("LEGACY_STATUS", {"flags": 2, "start_zone": 0})])
        self.assertFalse(pending.acked)
        self.assertFalse(pending.done)
        self.assertIsNone(link.last_feedback)

    def test_crc_failure_and_expired_partial_frame_recover_to_next_valid_frame(self):
        message = Message(ACTION_DONE, 1, 1, b"")
        valid = encode(message)
        corrupt = valid[:-1] + bytes((valid[-1] ^ 1,))
        decoder = Framer()
        self.assertEqual(decoder.feed(corrupt + valid, 0.), [message])
        self.assertGreater(decoder.errors, 0)
        self.assertEqual(decoder.feed(valid[:5], .01), [])
        self.assertEqual(decoder.feed(b"", .2), [])
        self.assertEqual(decoder.feed(valid, .21), [message])

    def test_async_action_needs_matching_ack_then_done(self):
        link, writes = self.link()
        pending = link.request(GRIP, 1, 1.)
        sent = Framer().feed(writes[0], 1.)[0]
        self.assertEqual(sent.payload, b"\x03\x01\x00\x00\x00")
        self.assertFalse(pending.done)
        link.poll(encode(self.feedback(pending, ACTION_ACK, b"\x01\x00\x00")), 1.1)
        link.poll(encode(self.feedback(pending, ACTION_STARTED)), 1.2)
        self.assertTrue(pending.acked)
        self.assertTrue(pending.started)
        self.assertFalse(link.consume())
        link.poll(encode(self.feedback(pending, ACTION_DONE)), 1.3)
        self.assertTrue(link.consume())
        self.assertIsNone(link.pending)

    def test_retry_reuses_identical_action_ids_and_has_bounded_ack_wait(self):
        link, writes = self.link(ack_timeout=.5, max_retries=2)
        first = link.request(GRIP, 0, 0.).message
        link.poll(b"", .5)
        link.poll(b"", 1.)
        link.poll(b"", 1.5)
        self.assertEqual(len(writes), 3)
        decoder = Framer()
        self.assertEqual([decoder.feed(raw, .01*i)[0] for i, raw in enumerate(writes)],
                         [first, first, first])
        self.assertEqual(link.error, "ACTION_ACK_TIMEOUT")
        self.assertFalse(link.pending.done)

    def test_status_carries_atomic_team_start_zone_and_match_state(self):
        link, writes = self.link()
        flags = STATUS_STOPPED | STATUS_HOST_ACTIVE
        payload = STATUS_STRUCT.pack(flags, 1, 4, 1, 0)
        link.poll(encode(Message(STATUS, 17, 0, payload)), 1.)
        self.assertEqual(list(link.events), [("STATUS", {
            "flags": flags, "team": 1, "start_zone": 4, "match_started": True,
            "active_action_id": 0, "control": 1,
        })])
        self.assertEqual(link.last_feedback, 1.)
        self.assertEqual(writes, [])

    def test_invalid_status_fields_are_not_published(self):
        for team, zone, started in ((2, 1, 1), (1, 5, 1), (1, 1, 2)):
            with self.subTest(team=team, zone=zone, started=started):
                link, _ = self.link()
                payload = STATUS_STRUCT.pack(STATUS_STOPPED, team, zone, started, 0)
                link.receive(Message(STATUS, 1, 0, payload), 0.)
                self.assertEqual(link.error, "INVALID_STATUS_FIELDS")
                self.assertEqual(list(link.events), [])

    def test_stale_ack_or_done_cannot_complete_current_action(self):
        link, _ = self.link()
        pending = link.request(GRIP, 1, 0.)
        link.receive(Message(ACTION_ACK, pending.message.sequence_id+1,
                             pending.message.action_id, b"\x01\x00\x00"), .1)
        self.assertFalse(pending.acked)
        link.receive(self.feedback(pending, ACTION_ACK, b"\x01\x00\x00"), .2)
        link.receive(Message(ACTION_DONE, pending.message.sequence_id,
                             pending.message.action_id+1, b""), .3)
        self.assertFalse(pending.done)
        self.assertFalse(link.consume())
        self.assertEqual(link.error, "")

    def test_malformed_ack_and_done_before_ack_are_rejected(self):
        for kind, payload, error in (
                (ACTION_ACK, b"\x02\x00\x00", "MALFORMED_ACTION_ACK"),
                (ACTION_ACK, b"\x01", "MALFORMED_ACTION_ACK"),
                (ACTION_DONE, b"", "INVALID_ACTION_DONE")):
            with self.subTest(kind=kind, payload=payload):
                link, _ = self.link()
                pending = link.request(GRIP, 1, 0.)
                link.receive(self.feedback(pending, kind, payload), .1)
                self.assertEqual(link.error, error)
                self.assertFalse(pending.done)

    def test_failed_action_keeps_error_reason_and_cannot_be_consumed_as_done(self):
        link, _ = self.link()
        pending = link.request(GRIP, 1, 0.)
        link.receive(self.feedback(pending, ACTION_ACK, b"\x01\x00\x00"), .1)
        link.receive(self.feedback(pending, ACTION_FAILED, b"\x04\x00"), .2)
        self.assertTrue(pending.failed)
        self.assertEqual(pending.error_code, 4)
        self.assertEqual(link.error, "ACTION_FAILED_ENCODER_FAULT")
        self.assertFalse(link.consume())

    def test_cancel_matches_active_ids_and_requires_extended_cancel_ack(self):
        link, writes = self.link()
        pending = link.request(GRIP, 1, 0.)
        self.assertTrue(link.cancel_pending(.1))
        self.assertFalse(link.cancel_pending(.15))
        cancel = Framer().feed(writes[-1], .2)[0]
        self.assertEqual(cancel.msg_type, ACTION_CANCEL)
        self.assertEqual((cancel.sequence_id, cancel.action_id),
                         (pending.message.sequence_id, pending.message.action_id))
        link.receive(self.feedback(pending, ACTION_CANCEL_ACK, b"\x01\x06\x00"), .2)
        self.assertEqual(link.error, "ACTION_CANCELLED")
        self.assertTrue(pending.failed)
        self.assertEqual(pending.error_code, 6)
        self.assertFalse(link.consume())

    def test_missing_feedback_and_cancel_ack_timeout_fail_without_success(self):
        link, _ = self.link(feedback_timeout=.5)
        pending = link.request(GRIP, 1, 0.)
        link.receive(self.feedback(pending, ACTION_ACK, b"\x01\x00\x00"), .1)
        link.poll(b"", .61)
        self.assertEqual(link.error, "FEEDBACK_LOST")
        self.assertFalse(pending.done)
        cancelled, _ = self.link(feedback_timeout=.5)
        active = cancelled.request(GRIP, 1, 0.)
        cancelled.cancel_pending(.1)
        cancelled.poll(b"", .61)
        self.assertEqual(cancelled.error, "ACTION_CANCEL_TIMEOUT")
        self.assertFalse(active.done)


if __name__ == "__main__":
    unittest.main()
