# A2A integration guide

SAGE is a policy layer, not a transport implementation. A production integration should keep discovery, local evidence, routing, execution, and outcome evaluation as separate stages.

## End-to-end flow

1. Discover an Agent Card through an authenticated registry or trusted endpoint.
2. Verify identity, signature, security schemes, supported modes, and policy requirements outside SAGE.
3. Combine declared skill IDs with locally calibrated capability, cost, latency, permission, availability, and load evidence.
4. Call `route_with_trace` to obtain the selected route, feasible alternatives, and excluded-agent reasons.
5. Convert the selected route into an `ExecutionPlan`.
6. Dispatch each plan step through an A2A client while preserving dependency and cancellation semantics.
7. Evaluate the completed artifacts and feed the strongest available evidence to `record_outcome`.
8. Persist the learned state with `export_state`.

```mermaid
flowchart LR
    A["Authenticated Agent Cards"] --> B["Local evidence and policy"]
    B --> C["SAGE route_with_trace"]
    C --> D["ExecutionPlan"]
    D --> E["A2A client and task lifecycle"]
    E --> F["Artifact evaluator"]
    F --> G["record_outcome"]
    G --> H["Versioned state snapshot"]
```

## Safe Agent Card normalization

`profile_from_agent_card` only accepts scores for skill IDs actually declared by the card. It deliberately requires the caller to supply numeric capability, cost, and latency evidence instead of deriving trust from marketing text.

```python
from sprix_a2a import profile_from_agent_card

profile = profile_from_agent_card(
    card,
    agent_id="registry:coder-17",
    skill_scores={"coding": 0.91},
    cost=0.08,
    latency_ms=850,
    permissions=frozenset({"repo:read"}),
)
```

The returned `AgentCardProfile` retains card metadata for audit logs and exposes a validated SAGE `Agent` as `profile.agent`.

## Preserve human decisions

If the direction is recorded in a project conversation, start with
[extracting the current decisions](HISTORY.md). The resulting
`HumanDirection` works with the same proposal and result checks below.

Use this optional path when the user has chosen an approach that must survive
replanning. Store the current human-approved brief with the task, independently
of the original agent, the conversation history and any completed planning node.

```python
from dataclasses import replace
from sprix_sage import DirectionEvidence, HumanDirection

task = replace(task, direction=HumanDirection(
    revision="2",
    goal="Add search to the existing desktop app.",
    rationale="Customers work offline and depend on v1 plug-ins.",
    decisions={"index": "local", "plugin_api": "v1"},
))
assert task.direction_id is not None
proposal = DirectionEvidence(task.direction_id, {
    "index": "local", "plugin_api": "v1", "engine": "SQLite",
})
state = replace(state, direction_evidence={"compatible": proposal})
decision = router.route(task, state=state)
```

1. **Capture the user's decisions.** Use stable choice identifiers for decisions
   the user made. Keep the reasons in free text. Here `engine` is open. Changing
   the goal, rationale, choices, task ID or revision invalidates earlier evidence.
   Persist the latest brief outside the learning snapshot. Restore it when another
   person or AI resumes the job.
2. **Check proposed work.** After authenticating and authorizing candidates,
   share only the approved context they need. A trusted adapter or reviewer must
   extract the proposed choices for each agent and bind them to the direction ID
   that agent actually saw. Copying expected answers into evidence defeats the
   check. Recheck proposals if roles change. An Agent Card, a general promise
   to comply or a high artifact portability score supplies no such evidence.
3. **Route and dispatch.** Every selected agent, including a continuing owner,
   must cover every binding choice. A missing, stale, incomplete or conflicting
   proposal is excluded even in degraded mode. If none qualifies, obtain a
   corrected proposal or ask the user to resolve the disagreement. Never drop
   the brief to make routing succeed. Rebuild the plan against the latest task
   immediately before dispatch. Its payload contains the full brief and belongs
   only with authorized recipients. Audit traces contain an ID and reason codes.
4. **Check the combined deliverable.** Inspect the actual result independently
   using tests, an artifact evaluator or human review. Run the check before
   release, even when all individual proposals passed.

```python
# In this example an offline test and a plug-in compatibility test both passed.
observed = DirectionEvidence(task.direction_id, {"index": "local", "plugin_api": "v1"})
decision.validate_result(task, observed)  # Raises ValueError on drift or stale evidence.
router.record_outcome(decision, True, task=task, observed_direction=observed)
```

For a directed task, pass the current task to `record_outcome`. Positive
credit and bid calibration require result evidence. An unsuccessful run without an artifact can
be recorded with `router.record_outcome(decision, False, task=task)`.
Tasks without a brief keep the existing API and wire format.

The direction ID is a deterministic content reference. The client remains
responsible for identity, authenticity, evidence freshness, and mapping actual
behavior to choice IDs. Free text, trade-offs across multiple decisions and
implicit preferences require separate review. Run
`python -m examples.human_direction` for a complete offline example.

## Routing trace and execution plan

For an in-flight task, pass checkpoint-specific state instead of only an
overall progress estimate:

```python
from sprix_sage import ExecutionState

state = ExecutionState(
    active_agents=("planner",),
    active_assignments={"plan": "planner", "build": "planner"},
    completed_requirements=frozenset({"plan"}),
    inflight_requirement="build",
    inflight_progress=0.60,
    inflight_quality=0.74,
    artifact_transferability={"plan": 0.95, "build": 0.40},
)
```

List every finished prerequisite in `completed_requirements`. For example,
if `build` depends on `plan`, report `plan` as complete before marking
`build` in flight or complete. This also applies at zero in-flight progress.
Use `active_assignments` for work that is assigned but waiting to start.
Independent branches may finish in any order.

Both routing methods raise `ValueError` for a missing prerequisite before
scoring any route. Reconcile the checkpoint with verified work before
retrying. The router checks consistency and cannot verify the artifacts.

`inflight_quality` must come from an artifact evaluator or another observable
signal, not from the hidden benchmark profile. `artifact_transferability`
should describe actual serialization, tool state, files, and context that a
new owner can consume. When these fields are absent, SAGE falls back to its
coarser overall-progress path for backward compatibility.

```python
from sprix_a2a import execution_plan

trace = router.route_with_trace(task, bids, state)
audit_record = trace.to_dict()
plan = execution_plan(task, trace.selected)
transport_payload = plan.to_dict()
```

Bid ingestion is fail-closed: every supplied bid must target the routed task,
reference a registered agent, and be the only bid for that agent. Invalid bid
batches raise `ValueError` instead of being silently ignored or overwritten.

The execution plan contains ownership, executors, requirement assignments, dependency edges, communication edges, workload-sensitive estimated cost and latency, and the routing rationale. It intentionally contains no credentials and performs no network request. Inspect `decision.feasible` and `decision.constraint_violations` before dispatch; degraded plans never relax permissions but may exceed budget or deadline.

Only provide `ExecutionOutcome.pair_scores` when an evaluator measured a pair's
collaboration effect directly. Overall team success and individual scores do not
identify synergy, so the router no longer derives pair credit from them.

## Transport responsibilities

An A2A client built around the plan remains responsible for:

- endpoint authentication and secure transport;
- message and artifact serialization;
- streaming, polling, cancellation, and timeout handling;
- idempotency and retry policy;
- secret isolation and data-loss prevention;
- human approval for high-impact actions;
- evaluating artifacts before recording success.

Do not treat a successful routing decision as a successful task execution.
