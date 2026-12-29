import json
import unittest
from dataclasses import replace

from sprix_a2a import execution_plan
from sprix_sage import (
    Agent,
    DirectionEvidence,
    ExecutionOutcome,
    ExecutionState,
    HumanDirection,
    Mode,
    Requirement,
    SAGERouter,
    Task,
)


class HumanDirectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.direction = HumanDirection(
            "2", "Support offline use", "Sites have no network", {"store": "local", "api": "v1"}
        )
        self.task = Task(
            "offline",
            (Requirement("plan"), Requirement("build", depends_on=("plan",))),
            direction=self.direction,
        )
        self.agents = [
            Agent("owner", {"plan": 0.99, "build": 0.1}, 0.02, 300),
            Agent("fast", {"plan": 0.1, "build": 0.99}, 0.01, 100),
            Agent("peer", {"plan": 0.1, "build": 0.90}, 0.03, 300),
        ]
        self.match = DirectionEvidence(
            self.task.direction_id, {"store": "local", "api": "v1", "db": "sqlite"}
        )
        self.conflict = DirectionEvidence(self.task.direction_id, {"store": "cloud", "api": "v1"})
        self.state = ExecutionState(
            active_agents=("owner",),
            active_assignments={"plan": "owner", "build": "owner"},
            completed_requirements=frozenset({"plan"}),
            inflight_requirement="build",
            inflight_progress=0.5,
            artifact_transferability={"build": 1.0},
            direction_evidence={"fast": self.conflict, "peer": self.match},
        )

    def test_full_artifact_reuse_does_not_imply_direction_match(self) -> None:
        router = SAGERouter(self.agents, "owner", candidate_limit=1)
        state = replace(self.state, failed_agents=frozenset({"owner"}))
        baseline = router.route(
            replace(self.task, direction=None), state=replace(state, direction_evidence={})
        )
        trace = router.route_with_trace(self.task, state=state)
        self.assertEqual(baseline.agents, ("fast",))
        self.assertEqual(trace.selected.mode, Mode.HANDOFF)
        self.assertEqual(trace.selected.agents, ("peer",))
        self.assertEqual(trace.excluded_agents["fast"], ("direction_conflict",))
        self.assertEqual(trace.excluded_agents["owner"], ("failed", "direction_missing"))
        self.assertEqual(trace.eligible_agents, ("peer",))
        self.assertEqual(trace.selected.direction_id, self.task.direction_id)
        plan = execution_plan(self.task, trace.selected).to_dict()
        self.assertEqual(plan["direction"], self.direction.to_dict())
        self.assertEqual(plan["direction_id"], self.task.direction_id)
        self.assertEqual([step["requirement"] for step in plan["steps"]], ["build"])
        json.dumps(plan, allow_nan=False)
        for log in (trace.to_dict(), router.export_state()):
            serialized = json.dumps(log)
            for private in (self.direction.goal, self.direction.rationale, "sqlite", "cloud", "local"):
                self.assertNotIn(private, serialized)

    def test_every_collaborator_needs_current_evidence(self) -> None:
        router = SAGERouter(self.agents, "owner")
        state = ExecutionState(direction_evidence={"owner": self.match, "peer": self.match})
        trace = router.route_with_trace(self.task, state=state)
        self.assertEqual(trace.selected.mode, Mode.COLLABORATE)
        self.assertEqual(trace.selected.assignments, {"plan": "owner", "build": "peer"})
        for option in trace.alternatives:
            self.assertNotIn("fast", option.agents)
            self.assertEqual(option.direction_id, self.task.direction_id)

    def test_no_degraded_bypass_and_no_implicit_incumbent_approval(self) -> None:
        state = replace(self.state, direction_evidence={"fast": self.conflict})
        for degraded in (True, False):
            router = SAGERouter(self.agents, "owner", allow_degraded=degraded)
            with self.assertRaisesRegex(RuntimeError, "human direction"):
                router.route(replace(self.task, budget=0.0001), state=state)
        router = SAGERouter(self.agents, "owner")
        state = replace(self.state, direction_evidence={"owner": self.match})
        self.assertEqual(router.route(self.task, state=state).mode, Mode.SELF)
        with self.assertRaisesRegex(RuntimeError, "human direction"):
            router.route(self.task, state=replace(state, failed_agents=frozenset({"owner"})))
        with self.assertRaisesRegex(RuntimeError, "authorized"):
            router.route(replace(self.task, required_permissions=frozenset({"private"})), state=state)

    def test_stale_incomplete_and_unknown_proposals(self) -> None:
        router = SAGERouter(self.agents, "owner")
        state = replace(
            self.state,
            direction_evidence={
                "owner": self.match,
                "fast": replace(self.match, direction_id="previous"),
                "peer": replace(self.match, choices={"api": "v1"}),
            },
        )
        trace = router.route_with_trace(self.task, state=state)
        self.assertEqual(trace.excluded_agents["fast"], ("direction_stale",))
        self.assertEqual(trace.excluded_agents["peer"], ("direction_incomplete",))
        with self.assertRaisesRegex(ValueError, "unknown agents"):
            router.route(self.task, state=ExecutionState(direction_evidence={"ghost": self.match}))
        with self.assertRaisesRegex(ValueError, "requires a task"):
            router.route(replace(self.task, direction=None), state=state)

    def test_human_edits_invalidate_old_plans_and_feedback(self) -> None:
        router = SAGERouter(self.agents, "owner")
        decision = router.route(self.task, state=self.state)
        snapshot = router.export_state()
        for changed in (
            replace(self.task, task_id="other"),
            replace(self.task, direction=None),
            replace(self.task, direction=replace(self.direction, revision="3")),
            replace(self.task, direction=replace(self.direction, decisions={"api": "v2"})),
            replace(self.task, direction=replace(self.direction, rationale="New deployment")),
        ):
            with self.subTest(task=changed):
                with self.assertRaisesRegex(ValueError, "direction changed"):
                    execution_plan(changed, decision)
                with self.assertRaisesRegex(ValueError, "direction changed"):
                    router.record_outcome(decision, True, task=changed, observed_direction=self.match)
                if changed.direction is not None:
                    with self.assertRaisesRegex(RuntimeError, "human direction"):
                        router.route(changed, state=self.state)
        self.assertEqual(router.export_state(), snapshot)

    def test_merged_result_must_pass_before_any_positive_learning(self) -> None:
        router = SAGERouter(self.agents, "owner")
        decision = router.route(self.task, state=self.state)
        snapshot = router.export_state()
        with self.assertRaisesRegex(ValueError, "current task"):
            router.record_outcome(decision, True)
        with self.assertRaisesRegex(ValueError, "direction_missing"):
            router.record_outcome(decision, True, task=self.task)
        with self.assertRaisesRegex(ValueError, "direction_conflict"):
            decision.validate_result(self.task, self.conflict)
        for score in (True, ExecutionOutcome(False, requirement_scores={"build": 1})):
            with self.assertRaisesRegex(ValueError, "direction_conflict"):
                router.record_outcome(decision, score, task=self.task, observed_direction=self.conflict)
        self.assertEqual(router.export_state(), snapshot)
        router.record_outcome(decision, False, task=self.task)
        router.record_outcome(decision, True, task=self.task, observed_direction=self.match)
        self.assertEqual(router.success_model.updates, 2)

    def test_direction_and_evidence_snapshot_inputs(self) -> None:
        choices = {"api": "v1", "store": "local"}
        direction = replace(self.direction, decisions=choices)
        evidence = DirectionEvidence(self.task.direction_id, choices)
        choices["api"] = "v2"
        self.assertEqual(direction.reference(self.task.task_id), self.task.direction_id)
        self.assertIsNone(self.task.direction_issue(evidence))
        for invalid in ({}, {"": "v1"}, {"api": "   "}):
            with self.assertRaises(ValueError):
                replace(direction, decisions=invalid)
        with self.assertRaises(ValueError):
            replace(direction, goal=" ")
        with self.assertRaises(ValueError):
            replace(evidence, direction_id="")

    def test_legacy_payloads_omit_optional_direction(self) -> None:
        task = replace(self.task, direction=None)
        decision = SAGERouter(self.agents, "owner").route(task)
        self.assertNotIn("direction_id", decision.to_dict())
        payload = execution_plan(task, decision).to_dict()
        self.assertNotIn("direction", payload)
        self.assertNotIn("direction_id", payload)
        with self.assertRaisesRegex(ValueError, "direction changed"):
            execution_plan(self.task, decision)


if __name__ == "__main__":
    unittest.main()
