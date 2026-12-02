"""Decoding of real ``.replay`` command streams.

The fixture builds the same container the game writes: a header ending in
``<SAVE END>`` followed by length-prefixed blocks.  Keeping the fixture in the
test means the decoder is checked without depending on the machine's replay
folder.
"""

import struct
import tempfile
import unittest
from pathlib import Path

from rl.replay_data import (
    Command, parse_replay, ranking, team_summaries,
)


def _utf(text):
    raw = text.encode("utf-8")
    return struct.pack(">H", len(raw)) + raw


def _i32(value):
    return struct.pack(">i", value)


def _i64(value):
    return struct.pack(">q", value)


def _f32(value):
    return struct.pack(">f", value)


def _command_payload(*, team=0, action=None, order_type=None,
                     order_x=0.0, order_y=0.0, units=(), subs=0):
    body = bytearray()
    body.append(team)
    if order_type is not None:
        body.append(1)                       # order present
        body += _i32(2)                      # order kind
        body += _i32(-2) + _utf(order_type)  # custom unit type
        body += _f32(order_x) + _f32(order_y)
        body += _i64(-1)                     # unit reference
        body.append(1)                       # byte d
        body += _f32(-1.0) + _f32(-1.0)
        body += b"\x00\x00\x00"              # m, j, n
        body += b"\x00"                      # no order action
    else:
        body.append(0)
    body += b"\x00\x00"                      # e, g
    body += _i32(-1) + _i32(-1)              # action index, enum
    body += b"\x00"                          # no z point
    body += b"\x00"                          # o
    body += _i32(len(units))
    for unit_id in units:
        body += _i64(unit_id)
    body += b"\x00"                          # no team reference
    body += b"\x00"                          # no l point
    body += _i64(-1)                         # target id
    body += _utf(action or "-1")
    body += b"\x00"                          # f
    body += struct.pack(">h", 0)             # q
    body += b"\x00"                          # r
    body += _i32(subs)
    return bytes(body)


def _rc_block(frame, payload):
    inner = _i32(frame) + _utf("c") + struct.pack(">I", len(payload)) + payload
    return _utf("rc") + struct.pack(">I", len(inner)) + inner


def _chat_block(frame, speaker, text):
    payload = _i32(frame) + _i32(-1)
    if speaker:
        payload += b"\x01" + _utf(speaker)
    else:
        payload += b"\x00"
    payload += b"\x01" + _utf(text)
    return _utf("chat") + struct.pack(">I", len(payload)) + payload


def _metadata_block(frames, commands):
    text = (f"{{frames:{frames},time:1,commandCount:{commands},"
            f"resyncCount:0}}")
    payload = _i32(0) + b"\x00" + _utf(text)
    return (_utf("endReplayMetaData") + struct.pack(">I", len(payload))
            + payload)


def build_replay(blocks):
    header = (b"\x00\x13rustedWarfareReplay" + b"\x00" * 8
              + b"<SAVE END>")
    return header + b"".join(blocks)


def write_replay(blocks):
    path = Path(tempfile.mkdtemp()) / "fixture.replay"
    path.write_bytes(build_replay(blocks))
    return path


class ReplayDecodeTests(unittest.TestCase):
    def setUp(self):
        path = write_replay([
            _rc_block(0, _command_payload(
                team=4, order_type="extractorT1", order_x=200.0,
                order_y=400.0, units=(11,))),
            _rc_block(300, _command_payload(
                team=4, action="u_builder", units=(12,))),
            _rc_block(600, _command_payload(team=7, units=(21, 22), subs=2)),
            _chat_block(60, "alice", "gg"),
            _metadata_block(900, 3),
        ])
        self.replay = parse_replay(path)

    def test_metadata_is_parsed(self):
        self.assertEqual(self.replay.frames, 900)
        self.assertEqual(self.replay.metadata["commandCount"], 3)

    def test_build_command_keeps_team_type_position_and_units(self):
        command = self.replay.commands[0]
        self.assertEqual(command.team, 4)
        self.assertEqual(command.kind, "build")
        self.assertEqual(command.order_type, "extractorT1")
        self.assertEqual((command.order_x, command.order_y), (200.0, 400.0))
        self.assertEqual(command.units, (11,))
        self.assertEqual(command.game_s, 0.0)

    def test_train_command_is_named(self):
        command = self.replay.commands[1]
        self.assertEqual(command.kind, "train")
        self.assertEqual(command.action, "u_builder")
        self.assertAlmostEqual(command.game_s, 10.0)

    def test_movement_click_without_action(self):
        command = self.replay.commands[2]
        self.assertEqual(command.kind, "move")
        self.assertIsNone(command.action)
        self.assertEqual(command.units, (21, 22))
        self.assertEqual(command.sub_commands, 2)

    def test_chat_is_decoded(self):
        self.assertEqual(self.replay.chats[0]["speaker"], "alice")
        self.assertEqual(self.replay.chats[0]["text"], "gg")


class ReplaySummaryTests(unittest.TestCase):
    def setUp(self):
        path = write_replay([
            _rc_block(0, _command_payload(team=1, order_type="extractorT1")),
            _rc_block(90, _command_payload(team=1, action="u_c_tank")),
            _rc_block(900, _command_payload(team=1, action="extractorT2_0")),
            _rc_block(300, _command_payload(team=2, action="u_amphibiousJet")),
            _metadata_block(1800, 4),
        ])
        self.replay = parse_replay(path)

    def test_team_summaries_split_players(self):
        summaries = team_summaries(self.replay)
        self.assertEqual(set(summaries), {1, 2})
        self.assertEqual(summaries[1]["builds"]["extractorT1"], 1)
        self.assertEqual(summaries[1]["trains"]["u_c_tank"], 1)
        self.assertEqual(summaries[2]["trains"]["u_amphibiousJet"], 1)

    def test_economy_upgrades_outrank_one_unit_player(self):
        self.assertEqual(ranking(self.replay)[0][0], 1)

    def test_five_minute_buckets(self):
        summaries = team_summaries(self.replay)
        self.assertIn(0, summaries[2]["buckets"])
        self.assertEqual(summaries[2]["buckets"][0]["train"], 1)


class CommandKindTests(unittest.TestCase):
    def test_kind_classification(self):
        self.assertEqual(Command(frame=0, team=0,
                                 order_type="extractorT1").kind, "build")
        self.assertEqual(Command(frame=0, team=0,
                                 action="u_c_tank").kind, "train")
        self.assertEqual(Command(frame=0, team=0,
                                 action="extractorT2_0").kind, "upgrade")
        self.assertEqual(Command(frame=0, team=0).kind, "move")


if __name__ == "__main__":
    unittest.main()
