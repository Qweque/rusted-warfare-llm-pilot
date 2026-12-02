import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge.bot_runner import (BotRunner, DEFAULT_CHECKPOINT, FALLBACK_CHECKPOINT,
                               _owned_cells, action_key, featurize_observation,
                               resolve_checkpoint)
from bridge.pilot_api import PilotError
from bridge.rts.contracts import GridPoint, Receipt, ReceiptStage
from bridge.rts.observations import Observation, UnitObservation
from rl.real_bc import SCALARS

MAP = {"width": 80, "height": 80, "rows": ["." * 80] * 80,
       "resources": [{"x": 10, "y": 10}, {"x": 70, "y": 70}]}


def unit(uid, kind, x, y, *, building=False, domain="land", footprint=None):
    return UnitObservation(
        unit_id=uid, type=kind, domain="build" if building else domain,
        point=GridPoint(x, y), hp=100, max_hp=100, building=building,
        footprint=footprint,
    )


def default_own():
    return (
        unit(1, "builder", 10, 10, domain="build"),
        unit(2, "landFactory", 20, 20, building=True),
        unit(3, "extractorT1", 30, 30, building=True),
        unit(4, "c_tank", 40, 40),
    )


def make_obs(match="match-1", game_s=100, seq=None, own=None, enemies=None):
    return Observation(
        match_id=match, seq=seq if seq is not None else game_s,
        game_s=game_s, map_version=1,
        own=default_own() if own is None else own,
        enemies=(unit(9, "c_tank", 70, 70),) if enemies is None else enemies,
        funds=1500,
    )


FIXED_ACTIONS = [
    {"kind": "build", "builder_ids": [1], "building": "extractorT1",
     "x": 5, "y": 6, "action": "b_ext",
     "footprint": {"w": 2, "h": 2, "ox": 0, "oy": 0}},
    {"kind": "upgrade", "target_unit_id": 3, "building": "extractorT2",
     "action": "u_ext", "x": 30, "y": 30},
    {"kind": "train", "factory": 2, "unit_type": "c_tank", "action": "t_tank"},
    {"kind": "delegate", "unit_ids": [4]},
    {"kind": "move", "unit_ids": [4], "x": 40, "y": 50},
]


def fixed_planner(features, map_data, econ, army):
    assert features["scalars"].shape == (SCALARS,)
    assert features["grid"].shape == (7, 8, 8)
    return [dict(action) for action in FIXED_ACTIONS]


class FakePilot:
    """Records every Pilot call; no network, no real Receipt bookkeeping."""

    def __init__(self, obs, map_data=MAP):
        self.obs = obs
        self.link = SimpleNamespace(map_data=map_data)
        self.calls = []
        self._counter = 0

    def observe(self, timeout_s=15.0):
        if self.obs is None:
            raise PilotError("no observation from the game")
        return self.obs

    def _receipt(self):
        self._counter += 1
        game_s = self.obs.game_s if self.obs is not None else 0
        return Receipt(request_id=f"req-{self._counter}",
                       stage=ReceiptStage.DONE, game_s=game_s, accepted_count=1)

    def build(self, builder_ids, building, x, y, *, action=None,
              footprint=None, basis="", wait=True, skip_missing=False):
        self.calls.append({"verb": "build", "args": [list(builder_ids), building, x, y],
                           "kwargs": {"action": action, "footprint": footprint,
                                      "wait": wait}})
        return self._receipt()

    def upgrade(self, building_id, target_type, *, action=None, basis="", wait=True):
        self.calls.append({"verb": "upgrade", "args": [building_id, target_type],
                           "kwargs": {"action": action, "wait": wait}})
        return self._receipt()

    def train(self, factory_id, unit_type, *, action=None, basis="", wait=True):
        self.calls.append({"verb": "train", "args": [factory_id, unit_type],
                           "kwargs": {"action": action, "wait": wait}})
        return self._receipt()

    def delegate(self, unit_ids, *, wait=True, skip_missing=False):
        self.calls.append({"verb": "delegate", "args": [list(unit_ids)],
                           "kwargs": {"wait": wait}})
        return self._receipt()

    def move(self, unit_ids, x, y, *, basis="", wait=True, skip_missing=False):
        self.calls.append({"verb": "move", "args": [list(unit_ids), x, y],
                           "kwargs": {"wait": wait}})
        return self._receipt()


class AsyncPilot(FakePilot):
    """Like the real Pilot with wait=False: returns a request id, no receipt."""

    def __init__(self, obs, map_data=MAP):
        super().__init__(obs, map_data)
        self.link = SimpleNamespace(map_data=map_data, receipts={})

    def _rid(self):
        self._counter += 1
        return f"async-{self._counter}"

    def build(self, builder_ids, building, x, y, *, action=None,
              footprint=None, basis="", wait=True, skip_missing=False):
        self.calls.append({"verb": "build"})
        return self._rid()

    def upgrade(self, building_id, target_type, *, action=None, basis="", wait=True):
        self.calls.append({"verb": "upgrade"})
        return self._rid()

    def train(self, factory_id, unit_type, *, action=None, basis="", wait=True):
        self.calls.append({"verb": "train"})
        return self._rid()

    def delegate(self, unit_ids, *, wait=True, skip_missing=False):
        self.calls.append({"verb": "delegate"})
        return self._rid()

    def move(self, unit_ids, x, y, *, basis="", wait=True, skip_missing=False):
        self.calls.append({"verb": "move"})
        return self._rid()


DETAILS_BUILD = ({"id": "b_extractorT1", "target_type": "extractorT1",
                  "building": True, "produces_unit": False,
                  "footprint": {"w": 1, "h": 1, "ox": 0, "oy": 0}},)


def planner_obs():
    """Observation detailed enough for the real ``plan_actions``."""
    own = (
        UnitObservation(unit_id=1, type="builder", domain="build",
                        point=GridPoint(10, 10), hp=100, max_hp=100,
                        action_details=DETAILS_BUILD),
        UnitObservation(unit_id=2, type="commandCenter", domain="build",
                        point=GridPoint(11, 11), hp=100, max_hp=100,
                        building=True),
        unit(4, "c_tank", 14, 14),
    )
    return Observation(match_id="match-1", seq=1, game_s=60, map_version=1,
                       own=own, enemies=(), funds=1500)


class AsyncReceiptTests(unittest.TestCase):
    """A slow confirmation must not stall the decision loop."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pilot = AsyncPilot(make_obs())
        self.runner = BotRunner(
            self.pilot, planner=fixed_planner, policy=lambda features: (1, 2),
            interval=0.0, log_dir=self.tmp.name,
        )

    def _lines(self):
        path = next(Path(self.tmp.name).glob("session-*.jsonl"))
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def test_pending_command_is_logged_when_receipt_arrives(self):
        record = self.runner.tick()
        pending = [c for c in record["commands"] if c.get("pending")]
        self.assertTrue(pending)
        request_id = pending[0]["request_id"]
        self.pilot.link.receipts[request_id] = Receipt(
            request_id=request_id, stage=ReceiptStage.ACCEPTED,
            game_s=self.pilot.obs.game_s, accepted_count=1,
        )
        self.runner.tick()
        receipts = [line for line in self._lines()
                    if line.get("event") == "receipt"
                    and line.get("request_id") == request_id]
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]["kind"], "build")

    def test_received_ack_does_not_swallow_the_final_receipt(self):
        """The agent sends ``received`` first; the outcome arrives later."""
        record = self.runner.tick()
        pending = [c for c in record["commands"] if c.get("pending")]
        self.assertTrue(pending)
        request_id = pending[0]["request_id"]

        self.pilot.link.receipts[request_id] = Receipt(
            request_id=request_id, stage=ReceiptStage.RECEIVED,
            game_s=self.pilot.obs.game_s, accepted_count=0,
        )
        self.runner.tick()
        self.assertIn(request_id, self.runner._pending)
        self.assertEqual([line for line in self._lines()
                          if line.get("event") == "receipt"
                          and line.get("request_id") == request_id], [])

        self.pilot.link.receipts[request_id] = Receipt(
            request_id=request_id, stage=ReceiptStage.ACCEPTED,
            game_s=self.pilot.obs.game_s, accepted_count=1,
        )
        self.runner.tick()
        receipts = [line for line in self._lines()
                    if line.get("event") == "receipt"
                    and line.get("request_id") == request_id]
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]["receipt"]["stage"], "accepted")
        self.assertNotIn(request_id, self.runner._pending)


class RealPlannerTests(unittest.TestCase):
    """The real planner needs the Observation, not the featurized policy input."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pilot = FakePilot(planner_obs(), map_data=MAP)
        self.runner = BotRunner(
            self.pilot, policy=lambda features: (1, 0),
            interval=0.0, log_dir=self.tmp.name,
        )

    def test_real_planner_receives_observation_and_emits_commands(self):
        record = self.runner.tick()
        self.assertIsNotNone(record)
        verbs = [call["verb"] for call in self.pilot.calls]
        self.assertIn("build", verbs, record)
        build = self.pilot.calls[0]
        self.assertEqual(build["args"][0], [1])
        self.assertEqual(build["args"][1], "extractorT1")
        self.assertEqual(build["kwargs"]["action"], "b_extractorT1")
        self.assertEqual(build["kwargs"]["footprint"],
                         {"w": 1, "h": 1, "ox": 0, "oy": 0})
        # The decision row keeps funds/builder state so a build request that
        # produced nothing can be explained after the match.
        self.assertEqual(record["obs"], {
            "funds": 1500.0, "buildings": 1, "builders": 1,
            "idle_builders": 1, "enemies": 0})

    def test_a_builder_committed_to_a_site_gets_no_second_order(self):
        # The builder shows action "idle" here, but it is walking to the site
        # in the watch; the planner must not pick it for another build.
        self.runner._match_id = "match-1"  # keep the first tick from resetting
        self.runner._build_watches[(5, 6)] = (
            1.0, "extractorT1", (1, 1), (1,), 60.0, 1.0)

        self.runner.tick()

        self.assertNotIn("build",
                         [call["verb"] for call in self.pilot.calls])


class EnemyHintTests(unittest.TestCase):
    """Attack orders keep heading to where the enemy was last seen."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pilot = FakePilot(make_obs())
        self.runner = BotRunner(
            self.pilot, planner=fixed_planner, policy=lambda features: (0, 0),
            interval=0.0, log_dir=self.tmp.name,
        )

    def _obs(self, match="match-1", game_s=100, enemies=()):
        return Observation(
            match_id=match, seq=game_s, game_s=game_s, map_version=1,
            own=default_own(), enemies=enemies, funds=1500,
        )

    def test_last_seen_enemy_position_survives_fog(self):
        self.runner.tick()
        self.assertEqual(self.runner._enemy_hint, (70, 70))

        self.pilot.obs = self._obs(game_s=110)
        self.runner.tick()
        self.assertEqual(self.runner._enemy_hint, (70, 70))

    def test_a_new_match_clears_the_hint(self):
        self.runner.tick()

        self.pilot.obs = self._obs(match="match-2", game_s=5)
        self.runner.tick()
        self.assertIsNone(self.runner._enemy_hint)


class BuildSiteFeedbackTests(unittest.TestCase):
    """Sites the engine silently refuses must not be retried forever."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pilot = FakePilot(make_obs(game_s=100))
        self.runner = BotRunner(
            self.pilot, planner=fixed_planner, policy=lambda features: (1, 2),
            interval=0.0, log_dir=self.tmp.name,
        )

    def _obs(self, game_s, own=None, match="match-1"):
        return Observation(
            match_id=match, seq=game_s, game_s=game_s, map_version=1,
            own=default_own() if own is None else own, enemies=(), funds=1500,
        )

    def test_owned_cells_follow_the_building_footprint(self):
        placed = unit(7, "landFactory", 10, 10, building=True,
                      footprint=(3, 3, -1, -1))
        self.assertEqual(_owned_cells([placed]), {
            (x, y) for x in (9, 10, 11) for y in (9, 10, 11)})

    def test_owned_cells_fall_back_to_the_anchor_for_unknown_footprints(self):
        placed = unit(7, "landFactory", 10, 10, building=True)
        self.assertEqual(_owned_cells([placed]), {(10, 10)})

    def test_pending_sites_reserve_the_whole_footprint(self):
        # Two 3x5 factory sites one cell apart would overlap and the game
        # refuses the second; the planner must see every cell of the first.
        self.runner._build_watches[(10, 20)] = (
            5.0, "landFactory", (3, 5), (), 12.0, 5.0)

        cells, kinds = self.runner._pending_sites()

        self.assertEqual(kinds, ["landFactory"])
        self.assertEqual(cells, {(x, y) for x in (10, 11, 12)
                                 for y in range(20, 25)})

    def test_pending_sites_expose_their_builders(self):
        self.runner._build_watches[(10, 20)] = (
            5.0, "landFactory", (3, 5), (7, 8), 12.0, 5.0)
        self.runner._build_watches[(30, 40)] = (
            5.0, "extractorT1", (1, 1), (9,), 12.0, 5.0)
        self.assertEqual(self.runner._busy_builder_ids(), {7, 8, 9})

    def test_pending_reserve_holds_each_site_price(self):
        self.runner._build_watches[(10, 20)] = (
            5.0, "landFactory", (3, 5), (), 12.0, 5.0)
        self.runner._build_watches[(30, 40)] = (
            5.0, "airFactory", (3, 4), (), 12.0, 5.0)
        self.runner._build_watches[(50, 60)] = (
            5.0, "c_antiAirTurret", (1, 1), (), 12.0, 5.0)
        self.assertEqual(self.runner._pending_reserve(), 1000 + 1200 + 500)

    def test_a_site_that_never_shows_up_is_blocked_after_the_settle_time(self):
        self.runner.tick()
        watch = self.runner._build_watches[(5, 6)]
        self.assertEqual(watch[0], 100.0)
        self.assertEqual(watch[1], "extractorT1")
        self.assertEqual(watch[2], (2, 2))
        self.assertEqual(watch[3], (1,))
        self.assertAlmostEqual(watch[4], 15.0)  # 6 s + 5 cells * 1.8 s

        self.pilot.obs = self._obs(105)      # still inside the settle window
        self.runner.tick()
        self.assertEqual(self.runner._blocked_cells, set())

        # Past the window but the builder is still 5 cells away: the walk is
        # extended instead of declaring the site refused (a false refusal cost
        # the home pool 90 s in 1v1zd).
        self.pilot.obs = self._obs(116)
        self.runner.tick()
        self.assertEqual(self.runner._blocked_cells, set())
        self.assertEqual(self.runner._build_watches[(5, 6)][0], 116.0)
        self.assertEqual(self.runner._build_watches[(5, 6)][5], 100.0)

        # 60 s after the first submission the walk estimate is no longer
        # trusted: the site is refused.
        self.pilot.obs = self._obs(161)
        self.runner.tick()
        self.assertEqual(self.runner._blocked_cells,
                         {(5, 6), (6, 6), (5, 7), (6, 7)})
        self.assertEqual(self.runner._build_watches, {})

    def test_a_distant_site_gets_a_longer_window_and_keeps_its_first_clock(self):
        far_own = (
            unit(1, "builder", 40, 40, domain="build"),
            unit(2, "landFactory", 20, 20, building=True),
            unit(3, "extractorT1", 30, 30, building=True),
            unit(4, "c_tank", 40, 40),
        )
        self.pilot.obs = self._obs(100, own=far_own)
        self.runner.tick()
        watch = self.runner._build_watches[(5, 6)]
        self.assertAlmostEqual(watch[4], 69.0)  # 6 s + 35 cells * 1.8 s

        self.pilot.obs = self._obs(125, own=far_own)  # resubmitted at 25 s
        self.runner.tick()
        self.assertEqual(self.runner._build_watches[(5, 6)][0], 100.0)
        self.assertEqual(self.runner._blocked_cells, set())

        self.pilot.obs = self._obs(170, own=far_own)  # past 60 s of waiting
        self.runner.tick()
        self.assertEqual(self.runner._blocked_cells,
                         {(5, 6), (6, 6), (5, 7), (6, 7)})

    def test_losing_the_builders_forgets_the_site_without_blocking_it(self):
        self.runner.tick()
        self.pilot.obs = self._obs(104, own=default_own()[1:])
        self.runner.tick()
        self.assertEqual(self.runner._build_watches, {})
        self.assertEqual(self.runner._blocked_cells, set())

    def test_builders_dying_far_from_base_block_the_site(self):
        # 1v1za: builders died at the 39-cell pool over and over while the
        # enemy extractor was invisible under fog; without blocking the cell
        # the macro asked for it every decision for 250 s.
        own = (
            unit(1, "builder", 10, 10, domain="build"),
            unit(2, "commandCenter", 40, 40, building=True),
            unit(3, "landFactory", 42, 42, building=True),
        )
        self.pilot.obs = self._obs(100, own=own)
        self.runner.tick()
        self.assertIn((5, 6), self.runner._build_watches)

        self.pilot.obs = self._obs(104, own=own[1:])   # builder died
        self.runner.tick()
        self.assertEqual(self.runner._build_watches, {})
        self.assertEqual(self.runner._blocked_cells,
                         {(5, 6), (6, 6), (5, 7), (6, 7)})

    def test_a_building_that_appears_clears_the_watch_without_blocking(self):
        self.runner.tick()

        own = default_own() + (
            unit(7, "extractorT1", 5, 6, building=True),)
        self.pilot.obs = self._obs(104, own=own)
        self.runner.tick()

        self.assertEqual(self.runner._build_watches, {})
        self.assertEqual(self.runner._blocked_cells, set())

    def test_a_rejected_submission_is_not_watched(self):
        def failing_build(*args, **kwargs):
            raise PilotError("invalid action")

        self.pilot.build = failing_build
        self.runner.tick()
        self.assertEqual(self.runner._build_watches, {})

    def test_a_blocked_cell_is_retried_after_the_ttl(self):
        self.runner.tick()
        self.pilot.obs = self._obs(161)   # 60 s of walking, then refused
        self.runner.tick()
        self.assertTrue(self.runner._blocked_cells)

        self.pilot.obs = self._obs(240)   # 79 s: still inside the 90 s TTL
        self.runner.tick()
        self.assertTrue(self.runner._blocked_cells)

        self.pilot.obs = self._obs(255)   # 94 s: the pool may be free again
        self.runner.tick()
        self.assertEqual(self.runner._blocked_cells, set())

    def test_a_home_pool_is_retried_much_sooner_than_a_far_one(self):
        # The home pool is the income floor.  1v1zd blocked its own home pool
        # for 90 s twice and had no extractor for the rest of the match.
        own = default_own() + (
            unit(5, "commandCenter", 8, 8, domain="build", building=True),)
        self.pilot.obs = self._obs(100, own=own)
        self.runner.tick()
        self.pilot.obs = self._obs(161, own=own)
        self.runner.tick()
        self.assertTrue(self.runner._blocked_cells)

        self.pilot.obs = self._obs(180, own=own)   # 19 s: still blocked
        self.runner.tick()
        self.assertTrue(self.runner._blocked_cells)

        self.pilot.obs = self._obs(188, own=own)   # 27 s: retry allowed
        self.runner.tick()
        self.assertEqual(self.runner._blocked_cells, set())

    def test_blocked_sites_reset_on_a_new_match(self):
        self.runner.tick()
        self.pilot.obs = self._obs(161)
        self.runner.tick()
        self.assertTrue(self.runner._blocked_cells)

        self.pilot.obs = self._obs(5, match="match-2")
        self.runner.tick()
        self.assertEqual(self.runner._blocked_cells, set())


class ProducePolicyTests(unittest.TestCase):
    """A teacher checkpoint's production decision must reach the planner."""

    def test_three_value_policy_passes_produce_to_the_planner(self):
        from unittest import mock

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        pilot = AsyncPilot(make_obs())
        runner = BotRunner(pilot, policy=lambda features: (0, 3, 5),
                           interval=0.0, log_dir=tmp.name)
        seen = {}

        def fake_plan(obs, map_data, econ, army, **kwargs):
            seen.update(kwargs)
            seen["econ"], seen["army"] = econ, army
            return []

        with mock.patch("bridge.action_mapping.plan_actions", fake_plan):
            record = runner.tick()

        self.assertEqual(seen["produce"], 5)
        self.assertEqual(record["produce"], 5)
        self.assertEqual(record["army"], 3)

    def test_two_value_policy_stays_backwards_compatible(self):
        from unittest import mock

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        pilot = AsyncPilot(make_obs())
        runner = BotRunner(pilot, policy=lambda features: (0, 1),
                           interval=0.0, log_dir=tmp.name)
        seen = {}

        def fake_plan(obs, map_data, econ, army, **kwargs):
            seen.update(kwargs)
            return []

        with mock.patch("bridge.action_mapping.plan_actions", fake_plan):
            record = runner.tick()

        self.assertIsNone(seen["produce"])
        self.assertNotIn("produce", record)


class ScriptedPolicyTests(unittest.TestCase):
    """A hand-written macro can replace the network without a checkpoint."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pilot = FakePilot(make_obs())

    def test_tick_uses_the_scripted_macro(self):
        runner = BotRunner(self.pilot, scripted="swarm", interval=0.0,
                           checkpoint=None, log_dir=self.tmp.name)
        record = runner.tick()
        self.assertIsNotNone(record)
        # One extractor on the default own set -> keep expanding (econ 1); a
        # factory exists and no artillery -> army 2.
        self.assertEqual(record["econ"], 1)
        self.assertEqual(record["army"], 2)
        self.assertEqual(runner.scripted.name, "swarm")

    def test_run_does_not_try_to_load_a_checkpoint(self):
        runner = BotRunner(self.pilot, scripted="swarm", interval=0.0,
                           checkpoint="does/not/exist.pt", log_dir=self.tmp.name)
        runner.run(max_cycles=1)
        self.assertIsNone(runner.checkpoint_used)


class CommanderPolicyTests(unittest.TestCase):
    """The LLM commander is the policy; the tick only executes its goals."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pilot = FakePilot(make_obs(game_s=100))

    def test_tick_executes_the_latest_directive(self):
        from bridge.llm_directive import Directive
        directive = Directive(
            econ_priority=("extractor", "factory"),
            targets={"extractor": 3, "factory": 3, "turret": 2},
            posture="defend", valid_until_game_s=200)
        seen = {}

        class FakeCommander:
            def __init__(self):
                self.observed = 0

            def observe(self, obs, map_data=None, extra=None):
                self.observed += 1

            def directive(self):
                return directive

        commander = FakeCommander()

        def planner(features, map_data, econ, army):
            seen["econ"], seen["army"] = econ, army
            return []

        runner = BotRunner(self.pilot, commander=commander, planner=planner,
                           interval=0.0, log_dir=self.tmp.name)
        record = runner.tick()
        self.assertIsNotNone(record)
        self.assertEqual(commander.observed, 1)
        # One extractor of three -> build extractor; posture defend -> army 4.
        self.assertEqual((seen["econ"], seen["army"]), (1, 4))

    def test_no_directive_yet_means_no_commands(self):
        class EmptyCommander:
            def observe(self, obs, map_data=None, extra=None):
                pass

            def directive(self):
                return None

        runner = BotRunner(self.pilot, commander=EmptyCommander(),
                           planner=fixed_planner, interval=0.0,
                           log_dir=self.tmp.name)
        self.assertIsNone(runner.tick())


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pilot = FakePilot(make_obs())
        self.runner = BotRunner(
            self.pilot, planner=fixed_planner, policy=lambda features: (1, 2),
            interval=0.0, log_dir=self.tmp.name,
        )

    def _records(self):
        paths = list(Path(self.tmp.name).glob("session-*.jsonl"))
        self.assertEqual(len(paths), 1)
        with paths[0].open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def test_commands_parameters_dedupe_and_match_reset(self):
        self.runner.tick()
        self.assertEqual(len(self.pilot.calls), 5)

        build = self.pilot.calls[0]
        self.assertEqual(build["verb"], "build")
        self.assertEqual(build["args"], [[1], "extractorT1", 5, 6])
        self.assertEqual(build["kwargs"]["action"], "b_ext")
        self.assertEqual(build["kwargs"]["footprint"],
                         {"w": 2, "h": 2, "ox": 0, "oy": 0})

        self.assertEqual(self.pilot.calls[1]["verb"], "upgrade")
        self.assertEqual(self.pilot.calls[1]["args"], [3, "extractorT2"])
        self.assertEqual(self.pilot.calls[2]["verb"], "train")
        self.assertEqual(self.pilot.calls[2]["args"], [2, "c_tank"])
        self.assertEqual(self.pilot.calls[3]["verb"], "delegate")
        self.assertEqual(self.pilot.calls[3]["args"], [[4]])
        self.assertEqual(self.pilot.calls[4]["verb"], "move")
        self.assertEqual(self.pilot.calls[4]["args"], [[4], 40, 50])

        # same plan 8 seconds later: everything is a duplicate
        self.pilot.obs = make_obs(game_s=108)
        self.runner.tick()
        self.assertEqual(len(self.pilot.calls), 5)

        # 11 seconds after the first send: the 10 s window has expired for
        # everything except the upgrade, which waits for UPGRADE_DEDUPE_WINDOW_S
        self.pilot.obs = make_obs(game_s=111)
        self.runner.tick()
        self.assertEqual(len(self.pilot.calls), 9)
        self.assertEqual([call["verb"] for call in self.pilot.calls[5:]],
                         ["build", "train", "delegate", "move"])

        # a new match clears the dedupe table even at a fresh clock
        self.pilot.obs = make_obs(match="match-2", game_s=200)
        self.runner.tick()
        self.assertEqual(len(self.pilot.calls), 14)

        records = self._records()
        self.assertEqual([record["game_s"] for record in records],
                         [100, 108, 111, 200])
        self.assertEqual([record["match_id"] for record in records],
                         ["match-1", "match-1", "match-1", "match-2"])
        self.assertTrue(all(record["econ"] == 1 and record["army"] == 2
                            for record in records))
        self.assertEqual(len(records[0]["actions"]), 5)
        self.assertEqual(len(records[0]["commands"]), 5)
        for command in records[0]["commands"]:
            self.assertIn(command["kind"], {a["kind"] for a in FIXED_ACTIONS})
            self.assertTrue(command["request_id"])
            self.assertEqual(command["receipt"]["stage"], "done")
            self.assertEqual(command["receipt"]["accepted_count"], 1)
        self.assertEqual(records[1]["commands"], [])
        self.assertEqual(len(records[1]["skipped"]), 5)
        self.assertTrue(all(item["reason"] == "duplicate"
                            for item in records[1]["skipped"]))

    def test_upgrade_waits_for_the_longer_window(self):
        # A T2 upgrade took 19 s -> 47 s in 1v1zd while the building kept
        # reporting T1, so the upgrade was re-clicked every 10 s.
        self.runner.tick()
        self.assertEqual(len(self.pilot.calls), 5)

        self.pilot.obs = make_obs(game_s=120)
        self.runner.tick()
        resend = [call["verb"] for call in self.pilot.calls[5:]]
        self.assertNotIn("upgrade", resend)
        self.assertEqual(len(resend), 4)

        self.pilot.obs = make_obs(game_s=136)
        self.runner.tick()
        resend = [call["verb"] for call in self.pilot.calls[9:]]
        self.assertIn("upgrade", resend)
        self.assertEqual(len(resend), 5)

    def test_dry_run_sends_nothing_but_logs(self):
        runner = BotRunner(
            self.pilot, planner=fixed_planner, policy=lambda features: (0, 0),
            interval=0.0, dry_run=True, log_dir=self.tmp.name,
        )
        runner.run(max_cycles=2)
        self.assertEqual(self.pilot.calls, [])

        records = self._records()
        self.assertEqual(len(records), 2)
        self.assertTrue(all(record["dry_run"] for record in records))
        self.assertTrue(all(len(record["commands"]) == 5 for record in records))
        self.assertTrue(all(command.get("dry_run") is True
                            for record in records for command in record["commands"]))

    def test_no_observation_and_no_own_units_wait(self):
        self.pilot.obs = None
        self.assertIsNone(self.runner.tick())
        self.assertEqual(self.pilot.calls, [])

        self.pilot.obs = make_obs(own=())
        self.assertIsNone(self.runner.tick())
        self.assertEqual(self.pilot.calls, [])

    def test_missing_map_data_waits(self):
        self.pilot.link = SimpleNamespace(map_data=None)
        self.assertIsNone(self.runner.tick())
        self.assertEqual(self.pilot.calls, [])

    def test_planner_error_does_not_crash_loop(self):
        def broken(*args):
            raise RuntimeError("planner is not ready")

        runner = BotRunner(self.pilot, planner=broken, policy=lambda f: (0, 0),
                           interval=0.0, log_dir=self.tmp.name)
        self.assertIsNone(runner.tick())
        self.assertEqual(self.pilot.calls, [])

    def test_malformed_action_is_logged_as_error(self):
        def bad_planner(*args):
            return [{"kind": "build"}, {"kind": "unknown"}]

        runner = BotRunner(self.pilot, planner=bad_planner,
                           policy=lambda f: (0, 0), interval=0.0,
                           log_dir=self.tmp.name)
        record = runner.tick()
        self.assertEqual(self.pilot.calls, [])
        errors = [command.get("error") for command in record["commands"]]
        self.assertEqual(len(errors), 2)
        self.assertTrue(all(errors))

    def test_command_error_is_logged_and_others_continue(self):
        def failing_train(*args, **kwargs):
            raise PilotError("not enough funds")

        self.pilot.train = failing_train
        record = self.runner.tick()
        self.assertIsNotNone(record)
        # build/upgrade/delegate/move still went out; only train failed
        self.assertEqual(len(self.pilot.calls), 4)
        failed = [command for command in record["commands"]
                  if command.get("error")]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["kind"], "train")
        self.assertIn("not enough funds", failed[0]["error"])


class StanceHysteresisTests(unittest.TestCase):
    """One defend decision must not recall the whole army."""

    def _runner(self, stances):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        seen = []

        def planner(features, map_data, econ, army):
            seen.append(army)
            return []

        queue = list(stances)

        def policy(features):
            army = queue.pop(0) if len(queue) > 1 else queue[0]
            return 0, army

        runner = BotRunner(FakePilot(make_obs()), planner=planner,
                           policy=policy, interval=0.0, log_dir=tmp.name)
        return runner, seen

    def test_a_single_flip_is_ignored(self):
        runner, seen = self._runner([3, 4, 3, 3])
        for _ in range(4):
            runner.tick()
        self.assertEqual(seen, [3, 3, 3, 3])

    def test_two_consecutive_votes_reverse_the_stance(self):
        runner, seen = self._runner([3, 4, 4, 4])
        for _ in range(4):
            runner.tick()
        self.assertEqual(seen, [3, 3, 4, 4])

    def test_a_production_action_resets_the_pending_vote(self):
        runner, seen = self._runner([3, 4, 1, 4, 4])
        for _ in range(5):
            runner.tick()
        self.assertEqual(seen, [3, 3, 1, 4, 4])


class FeaturizeTests(unittest.TestCase):
    def test_matches_real_bc_layout(self):
        obs = make_obs(game_s=300)
        features = featurize_observation(obs, MAP)
        scalars, grid = features["scalars"], features["grid"]
        self.assertEqual(scalars.shape, (SCALARS,))
        self.assertEqual(grid.shape, (7, 8, 8))
        self.assertAlmostEqual(float(scalars[0]), 1500 / 2000.0)
        self.assertAlmostEqual(float(scalars[1]), 0.5)
        self.assertAlmostEqual(float(scalars[2]), 0.25)       # 1 builder / 4
        self.assertAlmostEqual(float(scalars[6]), 1 / 3.0)    # 1 factory / 3
        self.assertAlmostEqual(float(scalars[18]), 1 / 25.0)  # own tank
        self.assertAlmostEqual(float(scalars[20]), 1 / 25.0)  # enemy tank
        # 2 own mobile units and 1 own building at (10,10)/(20,20)/(40,40)
        self.assertAlmostEqual(float(grid[0].sum()), 0.2)
        self.assertAlmostEqual(float(grid[2].sum()), 4.0 / 6.0)
        self.assertAlmostEqual(float(grid[4].sum()), 2.0)     # two resources

    def test_enemy_memory_keeps_a_sighted_force_when_fog_returns(self):
        memory = {}
        seen = make_obs(game_s=100, enemies=(unit(9, "c_tank", 70, 70),
                                             unit(10, "c_tank", 71, 70)))
        features = featurize_observation(seen, MAP, enemy_memory=memory)
        self.assertAlmostEqual(float(features["scalars"][20]), 2 / 25.0)

        hidden = make_obs(game_s=160, enemies=())
        features = featurize_observation(hidden, MAP, enemy_memory=memory)
        # 60 s without sighting halve the remembered force (2 -> 1).
        self.assertAlmostEqual(float(features["scalars"][20]), 1 / 25.0)

    def test_a_single_scout_does_not_erase_a_remembered_army(self):
        memory = {}
        featurize_observation(
            make_obs(game_s=100, enemies=(unit(9, "c_tank", 70, 70),
                                          unit(10, "c_tank", 71, 70))),
            MAP, enemy_memory=memory)
        features = featurize_observation(
            make_obs(game_s=104, enemies=(unit(9, "c_tank", 40, 40),)),
            MAP, enemy_memory=memory)
        self.assertAlmostEqual(float(features["scalars"][20]), 2 / 25.0)

    def test_the_remembered_force_fades_out(self):
        memory = {}
        featurize_observation(
            make_obs(game_s=100, enemies=(unit(9, "c_tank", 70, 70),
                                          unit(10, "c_tank", 71, 70))),
            MAP, enemy_memory=memory)
        features = featurize_observation(make_obs(game_s=400, enemies=()),
                                         MAP, enemy_memory=memory)
        self.assertEqual(float(features["scalars"][20]), 0.0)

    def test_the_enemy_memory_resets_on_a_new_match(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        pilot = FakePilot(make_obs(game_s=100))
        runner = BotRunner(pilot, planner=fixed_planner,
                           policy=lambda features: (1, 2), interval=0.0,
                           log_dir=tmp.name)
        runner.tick()
        self.assertEqual(runner._enemy_memory["counts"]["tank"], 1)

        pilot.obs = make_obs(match="match-2", game_s=5, enemies=())
        runner.tick()
        self.assertEqual(runner._enemy_memory["counts"]["tank"], 0)

    def test_action_keys(self):
        self.assertEqual(action_key(FIXED_ACTIONS[0]),
                         ("build", "extractorT1", 5, 6))
        self.assertEqual(action_key(FIXED_ACTIONS[1]), ("upgrade", 3))
        self.assertEqual(action_key(FIXED_ACTIONS[2]), ("train", 2, "c_tank"))
        self.assertEqual(action_key(FIXED_ACTIONS[3]), ("delegate", (4,)))
        self.assertEqual(action_key({"kind": "unknown"}), None)

    def test_checkpoint_resolution(self):
        if Path(DEFAULT_CHECKPOINT).is_file():
            self.assertEqual(resolve_checkpoint(DEFAULT_CHECKPOINT), DEFAULT_CHECKPOINT)
        elif Path(FALLBACK_CHECKPOINT).is_file():
            self.assertEqual(resolve_checkpoint(DEFAULT_CHECKPOINT), FALLBACK_CHECKPOINT)
        else:
            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint(DEFAULT_CHECKPOINT)
        with self.assertRaises(FileNotFoundError):
            resolve_checkpoint("no/such/checkpoint.pt")


if __name__ == "__main__":
    unittest.main()


class ActionChoiceTests(unittest.TestCase):
    """Deterministic openings can be broken with bounded exploration."""

    def test_a_dominant_action_is_kept_without_exploration(self):
        import torch
        from bridge.bot_runner import _choose

        logit = torch.tensor([10.0, 0.0, 0.0])
        for _ in range(10):
            self.assertEqual(_choose(logit), 0)

    def test_exploration_leaves_the_mode(self):
        import torch
        from bridge.bot_runner import _choose

        logit = torch.tensor([10.0, 0.0, 0.0])
        picks = {_choose(logit, explore=1.0, top_k=3) for _ in range(40)}
        self.assertTrue(picks)
        self.assertNotIn(0, picks)

    def test_seed_makes_the_sampler_repeatable(self):
        import torch
        from bridge.bot_runner import _choose

        logit = torch.tensor([1.0, 0.9, 0.8, 0.7])

        def sequence(seed):
            gen = torch.Generator()
            gen.manual_seed(seed)
            return [_choose(logit, gen, explore=0.33, top_k=3)
                    for _ in range(30)]

        self.assertEqual(sequence(7), sequence(7))
        self.assertNotEqual(sequence(7), sequence(11))

    def test_bad_exploration_is_rejected(self):
        from bridge.bot_runner import load_policy

        with self.assertRaises(ValueError):
            load_policy("unused.pt", explore=1.5)
