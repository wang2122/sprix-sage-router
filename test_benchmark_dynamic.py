import json
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from benchmark import make_agents
from benchmark_dynamic import (
    PROGRESS_POINTS,
    DynamicCase,
    _all_visible_plans,
    _remaining_task,
    _routing_task,
    evaluate_case,
    generate_dynamic_case,
    plans_for_case,
    summarize_dynamic_suite,
    write_progress_svg,
)
from benchmark_dynamic_evaluator import (
    ExecutionCheckpoint,
    evaluate_recovery,
    latent_requirement_score,
)
from sprix_types import Mode, Requirement, Task


class DynamicBenchmarkTests(unittest.TestCase):
    @staticmethod
    def _checkpoint() -> ExecutionCheckpoint:
        return ExecutionCheckpoint(
            active_agents=("generalist",),
            active_mode=Mode.SELF,
            completed_artifacts={},
            inflight_requirement="code",
            inflight_agent="generalist",
            inflight_fraction=0.2,
            inflight_quality=0.6,
            inflight_portability=0.4,
            elapsed_cost=0.02,
            elapsed_latency_ms=100,
        )

    def test_summary_is_reproducible_and_json_serializable(self) -> None:
        first = summarize_dynamic_suite((3,), 4, 2)
        second = summarize_dynamic_suite((3,), 4, 2)

        self.assertEqual(first, second)
        self.assertEqual(first["evaluator"], "checkpoint_artifact_v2")
        self.assertEqual(first["max_team_size"], 3)
        self.assertEqual(
            first["trajectory_replay"]["total_trajectories"],
            4,
        )
        points = first["progress_intervention"]["points"]
        self.assertEqual(tuple(point["progress"] for point in points), PROGRESS_POINTS)
        self.assertIn("static_coalition", first["trajectory_replay"]["strategies"])
        self.assertIn("dynamic_oracle", first["trajectory_replay"]["strategies"])
        json.dumps(first, sort_keys=True)
        with tempfile.TemporaryDirectory() as directory:
            figure = Path(directory) / "progress.svg"
            write_progress_svg(first, figure)
            svg = figure.read_text(encoding="utf-8")
            self.assertIn("Progress-aware SAGE", svg)
            self.assertIn('role="img"', svg)
            self.assertIn("seeds = 1", svg)

    def test_paired_utility_deltas_share_seeds_and_checkpoint_counts(self) -> None:
        report = summarize_dynamic_suite((3, 7), 3, 1)
        pools = report["pool_sensitivity"]
        self.assertEqual(set(pools), {"core", "core_plus_coder", "core_plus_researcher", "core_plus_vision"})
        self.assertEqual(pools["core"]["agent_ids"], ["generalist", "reviewer"])
        for replay in (report["trajectory_replay"], *pools.values()):
            self.assertEqual(replay["seeds"], [3, 7])
            self.assertEqual(replay["total_trajectories"], 6)
            strategies = replay["strategies"]
            for name, delta in replay["aware_minus_baseline_utility"].items():
                self.assertAlmostEqual(
                    delta["mean"],
                    strategies["progress_aware"]["utility"]["mean"] - strategies[name]["utility"]["mean"],
                )

    def test_failed_incumbent_forces_every_policy_to_use_an_eligible_peer(self) -> None:
        case = generate_dynamic_case(random.Random(3), 0)
        case = replace(
            case,
            task=replace(case.task, required_permissions=frozenset({"secure"})),
            checkpoint=replace(case.checkpoint, failed_agents=frozenset({"generalist"})),
        )
        agents = make_agents()
        _, plans = evaluate_case(case, agents)
        for name, plan in plans.items():
            with self.subTest(strategy=name):
                self.assertEqual(plan.mode, Mode.HANDOFF)
                self.assertEqual(plan.agents, ("reviewer",))
        unavailable = [replace(a, availability=0.0) if a.agent_id == "reviewer" else a for a in agents]
        with self.assertRaisesRegex(RuntimeError, "no eligible"):
            plans_for_case(case, unavailable)

    def test_all_actions_are_in_the_enumerated_space_including_idle_coordinator(self) -> None:
        agents = make_agents()
        task = Task("split", (Requirement("code"), Requirement("vision")), budget=1, deadline_ms=5000)
        checkpoint = self._checkpoint()
        case = DynamicCase(task, 0.4, checkpoint)
        legal = list(_all_visible_plans(_remaining_task(case), agents))
        _, plans = evaluate_case(case, agents)
        self.assertEqual(set(plans["static_greedy"].agents), {"generalist", "coder", "vision"})
        for plan in plans.values():
            self.assertTrue(
                any(
                    option.mode == plan.mode
                    and set(option.agents) == set(plan.agents)
                    and option.assignments == plan.assignments
                    for option in legal
                )
            )

    def test_evaluator_rejects_illegal_teams_even_with_valid_assignment_keys(self) -> None:
        task = Task("secured", (Requirement("code"),), required_permissions=frozenset({"secure"}))
        agents = {agent.agent_id: agent for agent in make_agents()}
        checkpoint = replace(self._checkpoint(), failed_agents=frozenset({"generalist"}))
        for mode, team in (
            (Mode.SELF, ("generalist",)),
            (Mode.SELF, ("reviewer",)),
            (Mode.HANDOFF, ("coder",)),
            (Mode.COLLABORATE, ("reviewer", "coder")),
            (Mode.COLLABORATE, ("generalist", "reviewer", "coder", "vision")),
        ):
            with self.subTest(team=team), self.assertRaises(ValueError):
                evaluate_recovery(task, 0.4, mode, team, {"code": team[0]}, agents, checkpoint)

    def test_checkpoint_never_gains_free_budget_or_time(self) -> None:
        case = generate_dynamic_case(random.Random(7), 0)
        task = replace(
            case.task,
            budget=case.checkpoint.elapsed_cost + 0.001,
            deadline_ms=case.checkpoint.elapsed_latency_ms + 10,
        )
        for projection in (_remaining_task, _routing_task):
            projected = projection(replace(case, task=task))
            self.assertAlmostEqual(projected.budget, 0.001)
            self.assertAlmostEqual(projected.deadline_ms, 10)
            with self.assertRaisesRegex(ValueError, "exhausted"):
                projection(replace(case, task=replace(task, budget=case.checkpoint.elapsed_cost)))

    def test_switch_waste_comes_from_artifact_portability(self) -> None:
        agents = make_agents()
        agent_map = {agent.agent_id: agent for agent in agents}
        requirement = Requirement("code", minimum=0.65)
        task = Task("artifact", (requirement,), budget=0.30, deadline_ms=2500)
        checkpoint = ExecutionCheckpoint(
            active_agents=("generalist",),
            active_mode=Mode.SELF,
            completed_artifacts={},
            inflight_requirement="code",
            inflight_agent="generalist",
            inflight_fraction=0.80,
            inflight_quality=latent_requirement_score("generalist", requirement, 0.5),
            inflight_portability=0.25,
            elapsed_cost=0.02,
            elapsed_latency_ms=500,
        )
        retained = evaluate_recovery(
            task,
            0.5,
            Mode.SELF,
            ("generalist",),
            {"code": "generalist"},
            agent_map,
            checkpoint,
        )
        switched = evaluate_recovery(
            task,
            0.5,
            Mode.HANDOFF,
            ("coder",),
            {"code": "coder"},
            agent_map,
            checkpoint,
        )

        self.assertEqual(retained.wasted_work, 0.0)
        self.assertAlmostEqual(switched.wasted_work, 0.60)
        self.assertLess(retained.added_cost, switched.added_cost)


if __name__ == "__main__":
    unittest.main()
