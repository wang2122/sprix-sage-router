# Examples

- `history_handoff.py` extracts three human corrections from `handoff_history.jsonl`, then rejects a cloud proposal and a second proposal with the wrong order of work.
- `human_direction.py` demonstrates a mid-project handoff, a conflicting proposal and an incompatible release caught before positive feedback.
- `a2a_execution_plan.py` normalizes Agent Card skills, produces an auditable routing trace, and converts the winner into a transport-neutral execution plan.
- `replan_and_persist.py` records failure evidence, replans around a failed incumbent, and restores the learned state in a new router instance.

Run from the repository root:

```bash
python -m sprix_history examples/handoff_history.jsonl
python -m examples.history_handoff
python -m examples.human_direction
python -m examples.a2a_execution_plan
python -m examples.replan_and_persist
```

The examples do not contact remote agents or write credentials. Replace the example card URLs and local scores only after your integration has authenticated the provider and calibrated its evidence.
