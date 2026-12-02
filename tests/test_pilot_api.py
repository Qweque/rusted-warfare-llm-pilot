import unittest
from types import SimpleNamespace

from bridge.pilot_api import Pilot, PilotError
from bridge.rts.contracts import GridPoint, Receipt, ReceiptStage
from bridge.rts.observations import Observation, UnitObservation


def unit(uid, kind, x, y, domain="land", building=False, details=(), delegated=False):
    return UnitObservation(
        unit_id=uid, type=kind, domain=domain, point=GridPoint(x, y),
        hp=100, max_hp=100, building=building, action_details=details,
        delegated=delegated,
    )


DETAILS_BUILDER = (
    {"id": "b_extractorT1", "target_type": "extractorT1", "building": True,
     "produces_unit": False, "footprint": {"w": 1, "h": 1, "ox": 0, "oy": 0}},
)
DETAILS_FACTORY = (
    {"id": "u_c_tank", "target_type": "c_tank", "building": False,
     "produces_unit": True},
)
DETAILS_EXTRACTOR = (
    {"id": "extractorT2_0", "target_type": "extractorT2", "building": True,
     "produces_unit": False},
)


class FakeLink:
    def __init__(self, obs):
        self.observations = SimpleNamespace(latest=obs)
        self.receipts = {}
        self.sent = []
        self._id = 0

    def wait_for_update(self, timeout_s=0.5):
        return False

    def send(self, command):
        self.sent.append(command)
        self._id += 1
        receipt = Receipt(request_id=command.request_id, stage=ReceiptStage.DONE,
                          game_s=command.created_game_s, accepted_count=1)
        self.receipts[command.request_id] = receipt


def make_obs():
    own = (
        unit(1, "builder", 10, 10, domain="build", details=DETAILS_BUILDER),
        unit(2, "landFactory", 20, 20, domain="build", building=True,
             details=DETAILS_FACTORY),
        unit(3, "extractorT1", 30, 30, domain="build", building=True,
             details=DETAILS_EXTRACTOR),
        unit(4, "c_tank", 40, 40),
    )
    return Observation(match_id="match-1", seq=7, game_s=123, map_version=1,
                       own=own, enemies=(), funds=1500)


class PilotApiTests(unittest.TestCase):
    def setUp(self):
        self.link = FakeLink(make_obs())
        self.pilot = Pilot(link=self.link, task_id="t1")

    def test_describe(self):
        info = self.pilot.describe()
        self.assertEqual(info["own"], 4)
        self.assertEqual(info["buildings"], 2)
        self.assertEqual(info["mobile"], 2)

    def test_move_payload_uses_x_y(self):
        self.pilot.delegate([4])
        self.pilot.move([4], 55, 66)
        move = self.link.sent[-1]
        self.assertEqual(move.verb, "move")
        self.assertEqual(move.payload["unit_ids"], [4])
        self.assertEqual((move.payload["x"], move.payload["y"]), (55, 66))
        self.assertEqual(move.base_seq, 7)
        self.assertEqual(move.created_game_s, 123)
        self.assertEqual(move.valid_until_s, 123 + 10)

    def test_build_resolves_action_and_footprint(self):
        self.pilot.build([1], "extractorT1", 12, 13)
        command = self.link.sent[-1]
        self.assertEqual(command.verb, "build")
        self.assertEqual(command.payload["action"], "b_extractorT1")
        self.assertEqual(command.payload["building"], "extractorT1")
        # The agent's BuildPayload expects [w, h], not the observation dict.
        self.assertEqual(command.payload["footprint"], [1, 1])
        self.assertEqual(command.payload["builder"], 1)
        self.assertEqual((command.payload["x"], command.payload["y"]), (12, 13))
        self.assertNotIn("builder_ids", command.payload)

    def test_build_multiple_builders_uses_target(self):
        self.pilot.build([1, 4], "extractorT1", 12, 13)
        command = self.link.sent[-1]
        self.assertEqual(command.payload["builders"], [1, 4])
        self.assertEqual(command.payload["target"], [12, 13])
        self.assertNotIn("x", command.payload)

    def test_build_auto_delegates_an_undelegated_builder(self):
        self.pilot.build([1], "extractorT1", 12, 13)
        verbs = [command.verb for command in self.link.sent]
        self.assertEqual(verbs, ["delegate", "build"])
        self.assertEqual(self.link.sent[0].payload["unit_ids"], [1])

    def test_delegated_unit_is_not_delegated_again(self):
        obs = make_obs()
        delegated = unit(1, "builder", 10, 10, domain="build",
                         details=DETAILS_BUILDER, delegated=True)
        obs = Observation(match_id=obs.match_id, seq=obs.seq, game_s=obs.game_s,
                          map_version=1, own=(delegated,) + obs.own[1:],
                          enemies=(), funds=obs.funds)
        link = FakeLink(obs)
        pilot = Pilot(link=link, task_id="t1")
        pilot.build([1], "extractorT1", 12, 13)
        self.assertEqual([command.verb for command in link.sent], ["build"])

    def test_train_resolves_action(self):
        self.pilot.train(2, "c_tank")
        command = self.link.sent[-1]
        self.assertEqual(command.payload["factory"], 2)
        self.assertEqual(command.payload["action"], "u_c_tank")
        self.assertIn("basis", command.payload)

    def test_upgrade_uses_target_position(self):
        self.pilot.upgrade(3, "extractorT2")
        command = self.link.sent[-1]
        self.assertEqual(command.payload["target_unit_id"], 3)
        self.assertEqual((command.payload["x"], command.payload["y"]), (30, 30))

    def test_unknown_unit_rejected(self):
        with self.assertRaises(PilotError):
            self.pilot.move([999], 1, 1)

    def test_missing_action_rejected(self):
        with self.assertRaises(PilotError):
            self.pilot.build([1], "landFactory", 1, 1)


if __name__ == "__main__":
    unittest.main()
