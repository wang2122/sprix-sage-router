"""Carry a human decision through a mid-project handoff and check the result."""

from dataclasses import replace

from sprix_a2a import execution_plan
from sprix_sage import (
    Agent,
    DirectionEvidence,
    ExecutionState,
    HumanDirection,
    Requirement,
    SAGERouter,
    Task,
)


def main() -> None:
    direction = HumanDirection(
        revision="2",
        goal="Add offline search to the existing desktop app.",
        rationale="Customers work without network access and still run v1 plug-ins.",
        decisions={"index": "local", "plugin_api": "v1"},
    )
    task = Task(
        "desktop-search",
        (Requirement("design"), Requirement("build", depends_on=("design",))),
        direction=direction,
    )
    assert task.direction_id is not None
    router = SAGERouter(
        [
            Agent("original", {"build": 0.5}, 0.1, 500),
            Agent("fast", {"build": 0.99}, 0.01, 200),
            Agent("compatible", {"build": 0.86}, 0.05, 400),
        ],
        "original",
    )
    # A trusted client inspects each proposal. The index implementation is open.
    state = ExecutionState(
        active_agents=("original",),
        active_assignments={"design": "original", "build": "original"},
        completed_requirements=frozenset({"design"}),
        inflight_requirement="build",
        inflight_progress=0.5,
        artifact_transferability={"build": 1.0},
        failed_agents=frozenset({"original"}),
        direction_evidence={
            "fast": DirectionEvidence(task.direction_id, {"index": "cloud", "plugin_api": "v1"}),
            "compatible": DirectionEvidence(
                task.direction_id, {"index": "local", "plugin_api": "v1", "engine": "SQLite"}
            ),
        },
    )
    baseline = router.route(replace(task, direction=None), state=replace(state, direction_evidence={}))
    trace = router.route_with_trace(task, state=state)
    decision = trace.selected
    payload = execution_plan(task, decision).to_dict()
    print("Without the brief:", baseline.agents)
    print("With the brief:", decision.agents, trace.excluded_agents["fast"])
    print("Instructions for the authorized receiver:", payload["direction"])

    # Simulate independent inspection of the merged release, even after a good proposal.
    for api_version in ("v2", "v1"):
        observed = DirectionEvidence(task.direction_id, {"index": "local", "plugin_api": api_version})
        try:
            decision.validate_result(task, observed)
        except ValueError as error:
            print("Hold release:", error)
            continue
        router.record_outcome(decision, True, task=task, observed_direction=observed)
        print("Release checks passed. Learning updates:", router.success_model.updates)


if __name__ == "__main__":
    main()
