"""Tests for the unattended campaign/skirmish loop helpers."""

import io
import json
import time
import unittest

import argparse
import tempfile
import threading
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from tools import campaign_loop
from tools.campaign_loop import (admin, admin_reason, army_thin,
                                builder_count, building_count, cannot_rebuild,
                                census_row, current_match_id,
                                dagger_confirmed, dagger_due,
                                dagger_row, defeated, match_won,
                                parse_map_pool, parse_teams, pick_map,
                                skirmish_label, skirmish_request,
                                stall_detected, study_intent_row, study_row,
                                take_over, wait_for_match)


def _serve(request_file, status_file, answers):
    """Answer each new request write with the next canned status line."""
    seen = ""
    for line in answers:
        deadline = time.time() + 5.0
        while time.time() < deadline:
            try:
                text = request_file.read_text(encoding="utf-8")
            except FileNotFoundError:
                text = ""
            if text and text != seen:
                seen = text
                status_file.write_text(line, encoding="utf-8")
                break
            time.sleep(0.01)


class AdminChannelTests(unittest.TestCase):
    """A refused request is an answer, not a dead game thread."""

    def test_error_line_completes_the_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            admin_dir = Path(tmp)
            (admin_dir / "ai-mode.status").write_text(
                "AI_TAKEOVER ok command=startup\n", encoding="utf-8")
            thread = threading.Thread(
                target=_serve,
                args=(admin_dir / "ai-mode.request", admin_dir / "ai-mode.status",
                      ["AI_TAKEOVER error command=takeover 3 1 "
                       "reason=ai_takeover_already_active"]),
                daemon=True)
            thread.start()
            status = admin(admin_dir, "takeover 3 1", timeout_s=3)
        self.assertEqual(admin_reason(status), "ai_takeover_already_active")

    def test_ok_line_has_no_reason(self):
        self.assertIsNone(admin_reason("AI_TAKEOVER ok command=takeover 3 1"))
        self.assertIsNone(admin_reason(""))

    def test_pending_line_is_not_an_answer(self):
        """The game echoes a ``pending`` line first; only the result counts."""
        with tempfile.TemporaryDirectory() as tmp:
            admin_dir = Path(tmp)
            status_file = admin_dir / "ai-mode.status"
            status_file.write_text("AI_TAKEOVER ok command=startup\n",
                                   encoding="utf-8")
            request_file = admin_dir / "ai-mode.request"

            def pending_then_result():
                deadline = time.time() + 3.0
                while time.time() < deadline and not request_file.exists():
                    time.sleep(0.01)
                time.sleep(0.2)
                status_file.write_text(
                    "AI_TAKEOVER command=pending request=dump 1\n",
                    encoding="utf-8")
                time.sleep(0.2)
                status_file.write_text(
                    "AI_TAKEOVER ok command=dump 1 count=0\n", encoding="utf-8")

            thread = threading.Thread(target=pending_then_result, daemon=True)
            thread.start()
            status = admin(admin_dir, "dump 1", timeout_s=3)
            thread.join(1.0)
        self.assertIn("count=0", status)

    def test_the_same_answer_twice_still_completes(self):
        """Starting the same skirmish twice returns the same status text."""
        answer = ("AI_TAKEOVER ok command=startskirmish 3 3 desert.tmx teams=2 "
                  "status=skirmish_options_opened")
        with tempfile.TemporaryDirectory() as tmp:
            admin_dir = Path(tmp)
            status_file = admin_dir / "ai-mode.status"
            status_file.write_text(answer + "\n", encoding="utf-8")
            request_file = admin_dir / "ai-mode.request"
            stop = threading.Event()

            def answer_every_write():
                count = 0
                while count < 2 and not stop.is_set():
                    if request_file.exists():
                        request_file.unlink()
                        time.sleep(0.05)
                        status_file.write_text(answer + "\n", encoding="utf-8")
                        count += 1
                    else:
                        time.sleep(0.01)

            thread = threading.Thread(target=answer_every_write, daemon=True)
            thread.start()
            first = admin(admin_dir, "startskirmish 3 3 desert.tmx teams=2",
                          timeout_s=3)
            second = admin(admin_dir, "startskirmish 3 3 desert.tmx teams=2",
                           timeout_s=3)
            stop.set()
        self.assertEqual(first, second)
        self.assertIn("teams=2", second)


class TakeOverRetryTests(unittest.TestCase):
    def _run(self, answers, attempts=3):
        with tempfile.TemporaryDirectory() as tmp:
            admin_dir = Path(tmp)
            (admin_dir / "ai-mode.status").write_text(
                "AI_TAKEOVER ok command=startup\n", encoding="utf-8")
            thread = threading.Thread(
                target=_serve,
                args=(admin_dir / "ai-mode.request", admin_dir / "ai-mode.status",
                      answers),
                daemon=True)
            thread.start()
            return take_over(admin_dir, 3, attempts=attempts, wait_s=0.05)

    def test_busy_takeover_is_retried_until_the_new_match_is_loaded(self):
        self.assertTrue(self._run([
            "AI_TAKEOVER error command=takeover 3 1 "
            "reason=ai_takeover_already_active",
            "AI_TAKEOVER ok command=takeover 3 2 status=active",
        ]))

    def test_a_different_error_is_not_retried(self):
        self.assertFalse(self._run([
            "AI_TAKEOVER error command=takeover 3 1 reason=no_active_match",
        ]))

    def test_only_already_active_attempts_end_in_failure(self):
        # Each retry carries a new nonce, so the reply line is never identical
        # to the previous one (the channel treats an unchanged line as stale).
        busy = ("AI_TAKEOVER error command=takeover 3 %d "
                "reason=ai_takeover_already_active")
        self.assertFalse(self._run([busy % 1, busy % 2, busy % 3], attempts=3))


class _FakeObs:
    def __init__(self, match_id, own=(1,)):
        self.match_id = match_id
        self.own = list(own)


class _FakePilot:
    def __init__(self, observations):
        self._queue = list(observations)

    def observe(self, timeout_s=2.0):
        return self._queue.pop(0) if len(self._queue) > 1 else self._queue[0]


class _FakeLink:
    class _Observations:
        def __init__(self, latest):
            self.latest = latest

    def __init__(self, latest):
        self.observations = self._Observations(latest)


class CurrentMatchTests(unittest.TestCase):
    def test_reads_the_streaming_match(self):
        self.assertEqual(current_match_id(_FakeLink(_FakeObs("match-7")), 0.2),
                         "match-7")

    def test_idle_link_returns_none(self):
        self.assertIsNone(current_match_id(_FakeLink(None), 0.2))


class WaitForMatchTests(unittest.TestCase):
    """The previous match keeps streaming; only a new id counts as started."""

    def test_an_avoided_match_is_not_accepted(self):
        pilot = _FakePilot([_FakeObs("match-8"), _FakeObs("match-8"),
                            _FakeObs("match-9")])
        self.assertEqual(wait_for_match(pilot, 2.0, avoid={"match-8"}),
                         "match-9")

    def test_no_new_match_in_time_returns_none(self):
        pilot = _FakePilot([_FakeObs("match-8")])
        self.assertIsNone(wait_for_match(pilot, 0.2, avoid={"match-8"}))


class DefeatDetectionTests(unittest.TestCase):
    """A defeated player keeps getting snapshots, so silence is not enough."""

    def test_no_loss_recorded_is_not_a_defeat(self):
        self.assertFalse(defeated(None, 1000.0, 20.0))

    def test_loss_within_the_grace_period_is_not_a_defeat(self):
        self.assertFalse(defeated(1000.0, 1019.0, 20.0))
        self.assertFalse(defeated(1000.0, 1020.0, 20.0))

    def test_loss_beyond_the_grace_period_is_a_defeat(self):
        self.assertTrue(defeated(1000.0, 1020.5, 20.0))


class CannotRebuildTests(unittest.TestCase):
    """A lone unit with no base can never come back; the match must end."""

    def test_a_stranded_combat_unit_cannot_rebuild(self):
        # Lake match-22: one helicopter at (0,0), no building, no builder.
        self.assertTrue(cannot_rebuild([{"building": False, "domain": "air"}]))

    def test_a_builder_alone_still_counts_as_rebuild_capable(self):
        self.assertFalse(cannot_rebuild([{"building": False, "domain": "build"}]))

    def test_a_building_alone_still_counts_as_rebuild_capable(self):
        self.assertFalse(cannot_rebuild([{"building": True, "domain": "land"}]))

    def test_an_empty_side_is_left_to_defeated(self):
        # The fully-eliminated case is ``defeated``'s job, not this one.
        self.assertFalse(cannot_rebuild([]))
        self.assertFalse(cannot_rebuild(None))


def census(*rows):
    body = ", ".join(
        "{team=%d, units=%d, buildings=%d, local=%s}" % row for row in rows)
    return f"AI_TAKEOVER ok command=teams teams=[{body}] count={len(rows)}"


class CensusRowTests(unittest.TestCase):
    def test_row_keeps_the_game_time_and_raw_census(self):
        raw = census((0, 9, 4, "true"), (1, 3, 2, "false"))
        row = census_row(123.5, raw)
        self.assertEqual(row["game_s"], 123.5)
        self.assertEqual(row["census"], raw)
        self.assertIn("ts", row)

    def test_row_is_json_serialisable(self):
        import json
        row = census_row(10, census((0, 1, 1, "true")))
        self.assertEqual(json.loads(json.dumps(row))["game_s"], 10.0)


class ParseTeamsTests(unittest.TestCase):
    def test_comma_and_space_separated_lists(self):
        self.assertEqual(parse_teams("0,1"), [0, 1])
        self.assertEqual(parse_teams("1"), [1])
        self.assertEqual(parse_teams("2 1 2"), [1, 2])

    def test_bad_id_is_rejected(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_teams("enemy")


class SkirmishRequestTests(unittest.TestCase):
    MAP = "maps/skirmish/[p2]Dire_Straight (2p) [by uber].tmx"

    def test_default_is_vs_all(self):
        self.assertEqual(skirmish_request(f"1 3 {self.MAP}"),
                         f"startskirmish 1 3 {self.MAP}")
        self.assertEqual(skirmish_request(f"1 3 {self.MAP}", 1),
                         f"startskirmish 1 3 {self.MAP}")

    def test_balanced_teams_append_the_option(self):
        self.assertEqual(skirmish_request(f"3 3 {self.MAP}", 2),
                         f"startskirmish 3 3 {self.MAP} teams=2")
        self.assertEqual(skirmish_request(f"5 3 maps/skirmish/[p6]Crossing (6p).tmx", 3),
                         "startskirmish 5 3 maps/skirmish/[p6]Crossing (6p).tmx teams=3")
        self.assertEqual(skirmish_request("7 3 maps/skirmish/[p8]x (8p).tmx", 4),
                         "startskirmish 7 3 maps/skirmish/[p8]x (8p).tmx teams=4")

    def test_unbalanced_or_bad_teams_are_rejected(self):
        for ai_count, teams in ((3, 3), (5, 2), (1, 2), (2, 2), (3, 5), (3, 6)):
            with self.assertRaises(ValueError, msg=f"{ai_count} AIs teams={teams}"):
                skirmish_request(f"{ai_count} 3 {self.MAP}", teams)

    def test_unreadable_label_is_rejected(self):
        with self.assertRaises(ValueError):
            skirmish_request("maps/skirmish/x.tmx", 2)


class SkirmishLabelTests(unittest.TestCase):
    """The label is the request string without the ``startskirmish`` prefix."""

    def test_a_map_is_appended_when_the_skirmish_omits_it(self):
        self.assertEqual(skirmish_label("1 3", None, "maps/x.tmx"),
                         "1 3 maps/x.tmx")

    def test_teams_suffix_is_kept(self):
        self.assertEqual(skirmish_label("1 3", 2, "maps/x.tmx"),
                         "1 3 maps/x.tmx teams=2")

    def test_without_a_map_the_old_behaviour_is_unchanged(self):
        self.assertEqual(skirmish_label("1 3 maps/x.tmx", None),
                         "1 3 maps/x.tmx")
        self.assertEqual(skirmish_label("1 3 maps/x.tmx", 2),
                         "1 3 maps/x.tmx teams=2")

    def test_an_existing_map_is_replaced(self):
        self.assertEqual(skirmish_label("1 3 maps/old.tmx", 2, "maps/new.tmx"),
                         "1 3 maps/new.tmx teams=2")


class MapPoolTests(unittest.TestCase):
    def test_a_bad_pool_entry_is_rejected(self):
        for value in ("maps/a.tmx,", "a.tmx", "maps/a.tmx,not-a-map"):
            with self.assertRaises(ValueError, msg=value):
                parse_map_pool(value)

    def test_three_matches_over_two_maps_rotate(self):
        pool = parse_map_pool("maps/a.tmx, maps/b.tmx")
        self.assertEqual([pick_map(pool, played) for played in range(3)],
                         ["maps/a.tmx", "maps/b.tmx", "maps/a.tmx"])


class MapPoolCliTests(unittest.TestCase):
    """A bad pool fails before any game connection is opened."""

    def _run(self, argv):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = campaign_loop.main(argv)
        return code, out.getvalue()

    def test_unknown_map_returns_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = self._run(["--admin-dir", tmp, "--skirmish", "1 3",
                                   "--map-pool", "not-a-map"])
        self.assertEqual(code, 1)
        self.assertIn("maps/", out)

    def test_empty_entry_returns_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = self._run(["--admin-dir", tmp, "--skirmish", "1 3",
                                   "--map-pool", "maps/a.tmx,"])
        self.assertEqual(code, 1)
        self.assertIn("map-pool", out)

    def test_map_pool_without_skirmish_returns_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = self._run(["--admin-dir", tmp,
                                   "--map-pool", "maps/a.tmx"])
        self.assertEqual(code, 1)
        self.assertIn("--skirmish", out)


class StudyRowTests(unittest.TestCase):
    """``dump <team>`` carries the whole enemy map as one JSON string."""

    def test_parses_the_embedded_unit_json(self):
        status = ('AI_TAKEOVER ok command=dump 1 team=1 count=2 '
                  'json=[{"id": 7, "type": "extractorT1", "x": 52, "y": 49},'
                  ' {"id": 8, "type": "c_tank", "x": 60, "y": 50}]')
        row = study_row(123.0, 1, status)
        self.assertEqual(row["game_s"], 123.0)
        self.assertEqual(row["team"], 1)
        self.assertEqual([u["type"] for u in row["units"]],
                         ["extractorT1", "c_tank"])

    def test_pending_placeholder_has_no_data(self):
        status = "AI_TAKEOVER command=pending request=dump 1"
        self.assertIsNone(study_row(10.0, 1, status))

    def test_broken_json_is_skipped(self):
        self.assertIsNone(study_row(10.0, 1, "AI_TAKEOVER ok command=dump 1 json=[{"))
        self.assertIsNone(study_row(10.0, 1, "AI_TAKEOVER ok command=dump 1 json={}"))


class StudyIntentRowTests(unittest.TestCase):
    """``dumpai <team>`` carries the built-in AI's own task list."""

    def test_parses_builder_intent(self):
        status = ('AI_TAKEOVER ok command=dumpai 1 team=1 ai=true '
                  'json=[{"kind": "build", "state": "WORKING", '
                  '"planned": "fabricatorT1", "target": [40.0, 61.0]}]')
        row = study_intent_row(77.0, 1, status)
        self.assertEqual(row["game_s"], 77.0)
        self.assertEqual(row["team"], 1)
        self.assertEqual(row["intent"][0]["planned"], "fabricatorT1")
        self.assertEqual(row["intent"][0]["target"], [40.0, 61.0])

    def test_state_dump_or_pending_is_not_intent(self):
        self.assertIsNone(study_intent_row(10.0, 1,
                                           "AI_TAKEOVER ok command=dump 1 json=[]"))
        self.assertIsNone(study_intent_row(10.0, 1,
                                           "AI_TAKEOVER command=pending request=dumpai 1"))

    def test_non_ai_team_reports_empty(self):
        status = ("AI_TAKEOVER ok command=dumpai 0 team=0 ai=false json=[]")
        row = study_intent_row(12.0, 0, status)
        self.assertEqual(row["intent"], [])


class VictoryCensusTests(unittest.TestCase):
    def test_only_the_local_team_left_is_a_victory(self):
        status = census((0, 9, 4, "true"))
        self.assertTrue(match_won(status))

    def test_enemy_units_or_buildings_mean_the_match_goes_on(self):
        self.assertFalse(match_won(census((0, 9, 4, "true"), (1, 3, 2, "false"))))
        self.assertFalse(match_won(census((0, 9, 4, "true"), (1, 0, 1, "false"))))
        self.assertFalse(match_won(census((0, 9, 4, "true"), (1, 1, 0, "false"))))

    def test_unreadable_or_local_less_census_is_not_a_victory(self):
        self.assertIsNone(match_won(""))
        self.assertIsNone(match_won("AI_TAKEOVER ok command=teams count=0"))
        self.assertIsNone(match_won(census((1, 3, 2, "false"))))


class _ObservedUnit:
    def __init__(self, building=False):
        self.building = building


class DaggerDueTests(unittest.TestCase):
    """The teacher steps in only when the student's army has collapsed."""

    def _due(self, game_s=120.0, own=(), in_window=False, last_end=None,
             after_s=60.0, cooldown_s=120.0):
        return dagger_due(1000.0, game_s, list(own), in_window, last_end,
                          after_s, cooldown_s, 30.0)

    def test_due_when_every_condition_holds(self):
        self.assertTrue(self._due())

    def test_not_before_the_after_time(self):
        self.assertFalse(self._due(game_s=59.0))

    def test_not_while_the_army_is_alive(self):
        self.assertFalse(self._due(own=[_ObservedUnit()]))

    def test_buildings_alone_do_not_count_as_army(self):
        self.assertTrue(self._due(own=[_ObservedUnit(building=True),
                                       _ObservedUnit(building=True)]))

    def test_not_during_a_window(self):
        self.assertFalse(self._due(in_window=True))

    def test_not_during_the_cooldown(self):
        self.assertFalse(self._due(game_s=200.0, last_end=100.0))
        self.assertTrue(self._due(game_s=220.0, last_end=100.0))

    def test_dicts_without_a_building_field_count_as_army(self):
        self.assertFalse(self._due(own=[{"type": "tank"}]))

    def test_a_thin_army_can_also_trigger(self):
        thin = [_ObservedUnit(), _ObservedUnit()]
        self.assertFalse(dagger_due(1000.0, 120.0, thin, False, None,
                                    60.0, 120.0, 30.0))
        self.assertTrue(dagger_due(1000.0, 120.0, thin, False, None,
                                   60.0, 120.0, 30.0, army_at_most=2))

    def test_an_economy_stall_can_also_trigger(self):
        alive = [_ObservedUnit(), _ObservedUnit(), _ObservedUnit()]
        self.assertFalse(dagger_due(1000.0, 200.0, alive, False, None,
                                    60.0, 120.0, 30.0))
        self.assertTrue(dagger_due(1000.0, 200.0, alive, False, None,
                                   60.0, 120.0, 30.0, stalled=True))

    def test_a_stall_still_respects_after_and_cooldown(self):
        alive = [_ObservedUnit()]
        self.assertFalse(dagger_due(1000.0, 30.0, alive, False, None,
                                    60.0, 120.0, 30.0, stalled=True))
        self.assertFalse(dagger_due(1000.0, 200.0, alive, False, 150.0,
                                    60.0, 120.0, 30.0, stalled=True))


class BuildingCountTests(unittest.TestCase):
    def test_counts_dicts_and_observed_objects(self):
        units = [_ObservedUnit(), _ObservedUnit(building=True),
                 {"building": True}, {"type": "tank"}]
        self.assertEqual(building_count(units), 2)
        self.assertEqual(building_count(None), 0)


class BuilderCountTests(unittest.TestCase):
    def test_counts_only_mobile_construction_units(self):
        units = [{"building": False, "domain": "build"},
                 {"building": True, "domain": "build"},
                 {"building": False, "domain": "land"}]
        self.assertEqual(builder_count(units), 1)
        self.assertEqual(builder_count(None), 0)


class StallDetectedTests(unittest.TestCase):
    """A stalled economy only hands over while a builder can recover it."""

    BUILDER = {"building": False, "domain": "build"}
    TANK = {"building": False, "domain": "land"}

    def test_a_stalled_economy_with_a_builder_triggers(self):
        self.assertTrue(stall_detected(200.0, 100.0, 60.0, 8, 10,
                                       [self.BUILDER]))

    def test_no_builder_left_does_not_trigger(self):
        # dagger-stall1 windows 2/3 had no builder; the teacher then retried
        # one dead extractor site for the whole window.
        self.assertFalse(stall_detected(200.0, 100.0, 60.0, 4, 10,
                                        [self.TANK]))

    def test_the_building_cap_is_respected(self):
        self.assertFalse(stall_detected(200.0, 100.0, 60.0, 11, 10,
                                        [self.BUILDER]))

    def test_the_flat_window_must_be_long_enough(self):
        self.assertFalse(stall_detected(150.0, 100.0, 60.0, 8, 10,
                                        [self.BUILDER]))

    def test_disabled_when_the_stall_seconds_are_zero(self):
        self.assertFalse(stall_detected(200.0, 100.0, 0.0, 1, 0,
                                        [self.BUILDER]))


class DaggerRowTests(unittest.TestCase):
    def test_window_boundary_row_shape(self):
        row = dagger_row("start", 121.4)
        self.assertEqual(set(row), {"ts", "event", "game_s"})
        self.assertEqual(row["event"], "start")
        self.assertEqual(row["game_s"], 121.4)
        json.dumps(row)


class DaggerCliTests(unittest.TestCase):
    def test_study_intent_alone_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(out):
                code = campaign_loop.main(["--admin-dir", tmp,
                                           "--study-intent"])
            self.assertEqual(code, 1)
            self.assertIn("study-intent", out.getvalue())

    def test_takeover_and_dagger_are_mutually_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(out):
                code = campaign_loop.main(["--admin-dir", tmp,
                                           "--takeover", "3", "--dagger", "3"])
            self.assertEqual(code, 1)
            self.assertIn("dagger", out.getvalue())
            self.assertIn("takeover", out.getvalue())


if __name__ == "__main__":
    unittest.main()


class DaggerConfirmTests(unittest.TestCase):
    """One empty snapshot must not hand the slot to the teacher."""

    def test_a_momentary_empty_snapshot_is_not_confirmed(self):
        self.assertFalse(dagger_confirmed(220.0, 219.5, 5.0))

    def test_a_sustained_thin_army_is_confirmed(self):
        self.assertTrue(dagger_confirmed(225.0, 220.0, 5.0))

    def test_never_thin_is_never_confirmed(self):
        self.assertFalse(dagger_confirmed(300.0, None, 5.0))

    def test_army_thin_counts_only_mobile_units(self):
        self.assertTrue(army_thin([_ObservedUnit(building=True),
                                   _ObservedUnit(building=True)], 0))
        self.assertFalse(army_thin([_ObservedUnit()] * 3, 2))
