"""Route against corrected human choices from an offline, synthetic chat."""

from pathlib import Path

from sprix_a2a import execution_plan
from sprix_history import extract_direction, read_history
from sprix_sage import Agent, DirectionEvidence, ExecutionState, Requirement, SAGERouter, Task


def main() -> None:
    history = Path(__file__).with_name("handoff_history.jsonl")
    draft = extract_direction(read_history(history.read_text(encoding="utf-8")))
    for item in draft.corrections:
        print(f"AI #{item.assistant_turn} → user #{item.turn}", item.key or item.kind, item.value)
    # The application chooses when to activate a reviewed draft.
    task = Task("desktop-search", (Requirement("build"),), direction=draft.to_direction(approach_key="顺序"))
    assert task.direction_id is not None
    router = SAGERouter(
        [
            Agent("original", {"build": 0.65}, 0.04, 600),
            Agent("fast", {"build": 0.99}, 0.01, 200),
            Agent("ui-first", {"build": 0.97}, 0.02, 280),
            Agent("offline", {"build": 0.86}, 0.05, 500),
        ],
        "original",
    )
    # The adapter inspected these two proposals independently of the dialogue.
    state = ExecutionState(
        active_agents=("original",),
        failed_agents=frozenset({"original"}),
        inflight_requirement="build",
        inflight_progress=0.50,
        direction_evidence={
            "fast": DirectionEvidence(
                task.direction_id,
                {
                    "索引": "云端",
                    "插件接口": "v1",
                    "顺序": "先验证旧插件兼容性，再做界面",
                },
            ),
            "ui-first": DirectionEvidence(
                task.direction_id,
                {
                    "索引": "本地",
                    "插件接口": "v1",
                    "顺序": "先做界面，再验证旧插件兼容性",
                },
            ),
            "offline": DirectionEvidence(
                task.direction_id,
                {
                    "索引": "本地",
                    "插件接口": "v1",
                    "顺序": "先验证旧插件兼容性，再做界面",
                },
            ),
        },
    )
    trace = router.route_with_trace(task, state=state)
    plan = execution_plan(task, trace.selected)
    print("Selected", plan.executor_agent_ids)
    print("Excluded", trace.excluded_agents)
    print("Current brief", plan.to_dict()["direction"])


if __name__ == "__main__":
    main()
