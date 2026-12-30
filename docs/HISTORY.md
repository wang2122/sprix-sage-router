# Recovering a person's decisions from project history

When a project changes hands, a file can tell the next developer what exists.
The conversation often explains why it exists and which alternatives the
person has ruled out. Use the transcript for **one project and one decision
authority**, in chronological order. The application selects that scope.

## Try the offline example

```bash
python -m sprix_history examples/handoff_history.jsonl
python -m examples.history_handoff
```

The [fixture](../examples/handoff_history.jsonl) is a synthetic Chinese
conversation. The first command prints a local JSON review report. The
second converts the current decisions to a routing brief and checks three
candidate proposals.

| User turn | What changed | What survives the handoff |
|---|---|---|
| 3 | The user rejects a cloud index because customers lose connectivity. | Store the index locally. |
| 5 | The assistant plans to build the interface first. | Verify compatibility with existing plug-ins before UI work. |
| 7 | The user rejects a move to v2 because customers still use old plug-ins. | Keep the v1 interface. |

The final assistant suggestion does not change the decisions. One candidate
proposes cloud storage. Another proposes local storage but reverses the
required order. Only the third proposal passes both checks.

## Import a transcript

Pass a UTF-8 file or pipe it into `python -m sprix_history -`. Supported input
formats are a JSON array, a JSON object with a `messages` array and JSON Lines
with one message per line. The CLI reads only that input. It never scans a
host's chat database. The Python API also accepts an iterable of messages.

```json
[
  {"role": "user", "content": "Goal: offline search. Use cloud for storage."},
  {"role": "assistant", "content": "I suggest storage = cloud."},
  {"role": "user", "content": "No, change storage from cloud to local because users work offline."}
]
```

Text can be a string or a list of text blocks with `type` equal to `text`,
`input_text` or `output_text`. Turn numbers count all input messages starting
at one. System, developer, tool and function messages are ignored. Markdown
block quotes and fenced code are stripped. Only user messages can supply
decisions. The immediately preceding assistant turn can supply a topic for
an explicit correction. Its turn number provides a pointer for review.

## Review and use the draft

```python
from pathlib import Path

from sprix_history import extract_direction, read_history
from sprix_sage import Requirement, Task

path = Path("examples/handoff_history.jsonl")
draft = extract_direction(read_history(path.read_text(encoding="utf-8")))
print(draft.goal, draft.approach, draft.decisions)
print(draft.corrections, draft.pending)

# Activate the reviewed synthetic example. Make the order a binding choice.
direction = draft.to_direction(approach_key="顺序")
task = Task("desktop-search", (Requirement("build"),), direction=direction)
```

- The local parser handles direct Chinese and English instructions such as
  `索引用云端`, `不要用云端，改成本地`, `先验证，再迁移`, `Use SQLite for storage`,
  `Change storage from cloud to local` and `Withdraw storage`.
- The latest explicit choice for each topic wins. A withdrawal removes it.
  A later return to a previous choice gets a fresh revision. The history
  preserves the human turn, previous assistant turn when relevant, rejected
  choice if stated, reason and the turn it superseded.
- `pending` contains unresolved feedback, including a refusal with no
  replacement. An explicit later decision for the same identified topic can
  clear it. An ambiguous topic requires review of the original conversation.
  `to_direction()` refuses unresolved drafts or drafts without binding choices.
  Supply `goal=...` if the project goal is known outside the transcript.
- The approach travels in the rationale. Pass `approach_key` to require the
  same order explicitly. The application must then check that order in each
  proposal and independently inspect the result. See the
  [handoff example](../examples/history_handoff.py) and
  [integration guide](INTEGRATION.md#preserve-human-decisions).

Reprocess the complete history after a correction. Persist the reviewed
brief with the task. Never use extracted choices as proof that an executor
agreed to the plan or produced a compliant result. Keep the local history
report private. It can contain user text and decisions that were later revoked.

## Optional semantic interpretation

Direct patterns can miss indirect instructions, paraphrases, partial
retractions or corrections that span several turns. They can also pick the
wrong topic. An empty pending list does not guarantee complete extraction.
For complex dialogue, an application can pass
`extract_direction(messages, interpret=my_model)`. The callback takes a
single prompt string containing extraction instructions and the filtered
conversation. It returns a JSON string with an ordered array of events.
Use an interpreter authorized to process the dialogue. No provider, network
request or credentials are built into the extractor.

For the English conversation above, two of the expected events are

```json
[
  {"turn": 1, "kind": "decision", "key": "storage", "value": "cloud"},
  {"turn": 3, "kind": "correction", "key": "storage", "value": "local", "rejected": "cloud", "reason": "users work offline"}
]
```

The parser checks event order, human source turns, event types, verbatim
values, reasons and rejected choices. When the local parser recognizes an
explicit replacement, keep the person's topic key (case-insensitive) and
return all choices and withdrawals for that topic in order within the turn.
Missing, extra or reordered choices raise `ValueError`. Reuse of a rejected
value needs its own locally recognized choice. For example, changing the
index from cloud to local and the backup from local to cloud is valid.
Reporting only a local backup cannot satisfy a correction to the index.

The parser restores the rejected choice and any stated reason even if the
callback labeled the replacement as a decision. If the topic cannot be
resolved locally, the callback must identify a single matching choice.
A copied phrase can still be misinterpreted.
Review the extraction before enabling binding constraints. The tests use
synthetic text and a simulated callback. They measure parser behavior and
do not establish real-model accuracy.
