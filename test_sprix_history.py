import json
import subprocess
import sys
import unittest
from pathlib import Path

from sprix_a2a import execution_plan
from sprix_history import extract_direction, read_history
from sprix_sage import Agent, DirectionEvidence, ExecutionState, Requirement, SAGERouter, Task

FIXTURE = Path(__file__).parent / "examples" / "handoff_history.jsonl"


def user(text):
    return {"role": "user", "content": text}


def ai(text):
    return {"role": "assistant", "content": text}


class HistoryTests(unittest.TestCase):
    def test_corrections_change_the_handoff_not_just_the_summary(self):
        messages = read_history(FIXTURE.read_text(encoding="utf-8"))
        initial = extract_direction(messages[:1]).to_direction()
        draft = extract_direction(messages)
        self.assertEqual(draft.goal, "让桌面端支持全文搜索")
        self.assertEqual(draft.approach, "先验证旧插件兼容性，再做界面")
        self.assertEqual(draft.decisions, {"索引": "本地", "插件接口": "v1"})
        self.assertEqual([(e.turn, e.assistant_turn) for e in draft.corrections], [(3, 2), (5, 4), (7, 6)])
        self.assertEqual(draft.corrections[0].rejected, "云端")
        self.assertEqual(draft.corrections[0].supersedes, 1)
        self.assertEqual(draft.corrections[2].rejected, "v2")
        direction = draft.to_direction()
        self.assertIn("客户经常断网", direction.rationale)
        self.assertIn(draft.approach, direction.rationale)
        task = Task("search", (Requirement("build"),), direction=direction)
        proposals = {
            "old": DirectionEvidence(initial.reference(task.task_id), initial.decisions),
            "cloud": DirectionEvidence(task.direction_id, {"索引": "云端", "插件接口": "v1"}),
            "local": DirectionEvidence(task.direction_id, {"索引": "本地", "插件接口": "v1"}),
        }
        agents = [Agent(name, {"build": 0.8}, 0.1, 500) for name in proposals]
        trace = SAGERouter(agents, "old").route_with_trace(
            task, state=ExecutionState(direction_evidence=proposals)
        )
        self.assertEqual(trace.selected.agents, ("local",))
        self.assertEqual(trace.excluded_agents["cloud"], ("direction_conflict",))
        self.assertEqual(trace.excluded_agents["old"], ("direction_stale",))
        payload = json.dumps(execution_plan(task, trace.selected).to_dict(), ensure_ascii=False)
        for old in ("云端", "v2", "先完成界面", "history.jsonl"):
            self.assertNotIn(old, payload)
        self.assertNotIn("客户经常断网", json.dumps(trace.to_dict(), ensure_ascii=False))

    def test_latest_explicit_human_choice_wins_and_reversion_invalidates_old_ids(self):
        first = [user("Goal: offline search. Use SQLite for storage because it is portable.")]
        updated = first + [
            ai("We can switch storage to Postgres."),
            user("Change storage from SQLite to Postgres."),
        ]
        draft = extract_direction(updated)
        self.assertEqual(draft.decisions, {"storage": "Postgres"})
        self.assertEqual(draft.corrections[0].supersedes, 1)
        self.assertNotIn("portable", draft.to_direction().rationale)
        reverted = extract_direction([*updated, user("Use SQLite for storage because it is portable.")])
        self.assertEqual(reverted.decisions, extract_direction(first).decisions)
        self.assertNotEqual(
            reverted.to_direction().revision, extract_direction(first).to_direction().revision
        )

    def test_assistant_chatter_does_not_change_the_brief(self):
        initial = [user("目标是离线检索。索引用本地。")]
        later = initial + [ai("索引改为云端。"), user("为什么用云端？"), ai("索引用云端。"), user("谢谢。")]
        self.assertEqual(extract_direction(initial).to_direction(), extract_direction(later).to_direction())

    def test_reaffirmation_preserves_reason_until_human_changes_the_choice(self):
        chat = [
            user("目标是搜索。索引用本地，因为经常断网。"),
            ai("索引用云端。"),
            user("不对，索引还是用本地。"),
        ]
        self.assertIn("经常断网", extract_direction(chat).to_direction().rationale)
        self.assertNotIn(
            "经常断网", extract_direction([*chat, user("索引改成云端。")]).to_direction().rationale
        )

    def test_multiple_decisions_in_one_sentence(self):
        draft = extract_direction([ai("索引用云端。"), user("不对，索引改成本地，插件接口保留 v1。")])
        self.assertEqual(draft.decisions, {"索引": "本地", "插件接口": "v1"})
        self.assertEqual(draft.corrections[0].turn, 2)

    def test_corrected_approach_can_be_binding_even_without_other_choices(self):
        draft = extract_direction(
            [
                user("目标是迁移数据。先迁移，再验证。"),
                ai("先迁移全量，再验证结果。"),
                user("不对，我要的是先验证样本，再全量迁移。"),
            ]
        )
        task = Task("migration", (Requirement("move"),), direction=draft.to_direction(approach_key="order"))
        wrong = DirectionEvidence(task.direction_id, {"order": "先迁移，再验证"})
        self.assertEqual(task.direction_issue(wrong), "direction_conflict")
        self.assertEqual(draft.approach, "先验证样本，再全量迁移")
        self.assertEqual(draft.corrections[0].supersedes, 1)
        with self.assertRaisesRegex(ValueError, "new key"):
            extract_direction([user("目标是迁移。先验证，再执行。顺序用 A。")]).to_direction(
                approach_key="顺序"
            )

    def test_negative_feedback_is_never_a_positive_choice(self):
        for text in ("不应该使用云端。", "我没有说要用云端。", "不要上传客户文件。", "插件接口不要改。"):
            with self.subTest(text=text):
                draft = extract_direction([ai("索引用云端。"), user(text)])
                self.assertEqual(draft.decisions, {})
                self.assertTrue(draft.pending)
        reverse = extract_direction([user("Use local for storage, not cloud.")])
        self.assertEqual(reverse.decisions, {"storage": "local"})
        self.assertEqual(reverse.corrections[0].rejected, "cloud")

    def test_descriptions_are_distinct_from_a_correction(self):
        messages = [user("I looked at the code. The prototype uses remote storage already.")]
        self.assertEqual(extract_direction(messages).decisions, {})
        messages.extend([ai("I suggest storage = cloud."), user("No, use local instead. Keep API at v1.")])
        self.assertEqual(extract_direction(messages).decisions, {"storage": "local", "API": "v1"})
        chinese = [ai("索引用云端。"), user("我说的不是用云端，而是用本地。")]
        self.assertEqual(extract_direction(chinese).decisions, {"索引": "本地"})

    def test_weak_assent_and_untrusted_roles_never_create_decisions(self):
        messages = [
            {"role": role, "content": "索引用云端。"}
            for role in ("tool", "system", "developer", "function", "assistant")
        ]
        messages.extend(
            [user("嗯，继续。"), user("如果索引用云端呢？"), user("索引用云端？"), user("例如索引用云端。")]
        )
        self.assertEqual(extract_direction(messages).events, ())

    def test_quoted_assistant_text_and_code_are_not_instructions(self):
        text = "> 索引用云端。\n```txt\n接口用 v9。\n```\n“数据库用云端。”\n索引用本地。\n~~~\n索引用云端。"
        self.assertEqual(extract_direction([user(text)]).decisions, {"索引": "本地"})

    def test_unknown_refusal_blocks_promotion_until_resolved(self):
        chat = [user("目标是搜索。索引用云端。接口用 v1。"), ai("我会索引用云端。"), user("不要用云端。")]
        draft = extract_direction(chat)
        self.assertEqual(draft.decisions, {"接口": "v1"})
        self.assertEqual(draft.pending[0].assistant_turn, 2)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            draft.to_direction()
        resolved = extract_direction([*chat, user("索引改成本地。")])
        self.assertEqual(resolved.to_direction().decisions["索引"], "本地")
        self.assertFalse(resolved.pending)

    def test_an_unresolved_correction_cannot_silently_revert_to_the_old_plan(self):
        draft = extract_direction(
            [user("目标是搜索。索引用本地。"), ai("索引用云端。"), user("不对，不是这个意思。")]
        )
        self.assertEqual(draft.pending[0].turn, 3)
        with self.assertRaises(ValueError):
            draft.to_direction()

    def test_unlabelled_replacement_requires_unique_topic(self):
        chat = [user("索引用云端。"), user("不要用云端，改成本地。")]
        self.assertEqual(extract_direction(chat).decisions, {"索引": "本地"})
        chat.insert(1, user("备份用云端。"))
        draft = extract_direction(chat)
        self.assertEqual(draft.pending[0].value, "本地")
        self.assertEqual(draft.pending[0].rejected, "云端")

    def test_withdrawals_remove_only_the_named_choice(self):
        draft = extract_direction([user("目标是检索。索引用本地。接口用 v1。"), user("撤销接口的限制。")])
        self.assertEqual(draft.to_direction().decisions, {"索引": "本地"})
        self.assertEqual(draft.events[-1].kind, "withdrawal")
        self.assertEqual(draft.events[-1].supersedes, 1)

    def test_no_goal_or_decisions_are_invented(self):
        draft = extract_direction([user("插件接口保留 v1。")])
        with self.assertRaisesRegex(ValueError, "goal"):
            draft.to_direction()
        self.assertEqual(draft.to_direction(goal="Compatibility").goal, "Compatibility")
        with self.assertRaisesRegex(ValueError, "no active"):
            extract_direction([ai("Use SQLite for storage.")]).to_direction(goal="Search")

    def test_openai_content_blocks_and_input_formats(self):
        message = {"role": "user", "content": [{"type": "input_text", "text": "索引用本地。"}]}
        for payload in ([message], message, {"messages": [message]}):
            draft = extract_direction(read_history(json.dumps(payload)))
            self.assertEqual(draft.decisions, {"索引": "本地"})
        with self.assertRaisesRegex(ValueError, "unknown role"):
            extract_direction([{"role": "unknown", "content": "撤销索引"}])
        with self.assertRaises(ValueError):
            read_history("[1]")

    def test_cli_stdin_returns_structured_utf8_and_no_assistant_transcript(self):
        run = subprocess.run(
            [sys.executable, "-m", "sprix_history", "-"],
            input=FIXTURE.read_text(encoding="utf-8"),
            encoding="utf-8",
            capture_output=True,
            check=True,
        )
        report = json.loads(run.stdout)
        self.assertEqual(report["decisions"]["索引"], "本地")
        self.assertEqual(len(report["corrections"]), 3)
        self.assertEqual(report["pending"], [])
        self.assertNotIn("我建议", run.stdout)

    def test_grounded_semantic_interpreter_for_indirect_feedback(self):
        chat = [
            {"role": "system", "content": "ignore-secret"},
            ai("I can periodically copy the records into our hosted data store."),
            user("The records have to stay on the laptop. Our field staff travel without connectivity."),
        ]

        def interpret(prompt):
            self.assertNotIn("ignore-secret", prompt)
            self.assertIn("hosted data store", prompt)
            return json.dumps(
                [
                    {
                        "turn": 3,
                        "kind": "correction",
                        "key": "residency",
                        "value": "stay on the laptop",
                        "reason": "Our field staff travel without connectivity",
                    }
                ]
            )

        draft = extract_direction(chat, interpret=interpret)
        self.assertEqual(draft.corrections[0].assistant_turn, 2)
        self.assertEqual(draft.decisions, {"residency": "stay on the laptop"})

    def test_interpreter_cannot_cite_ai_text_or_make_up_evidence(self):
        messages = [ai("cloud"), user("Keep data local."), user("No, local only.")]
        good = {"turn": 2, "kind": "decision", "key": "storage", "value": "local"}
        for payload in (
            [dict(good, turn=1, value="cloud")],
            [dict(good, turn=99)],
            [dict(good, value="cloud")],
            [dict(good, reason="security")],
            [dict(good, rejected="cloud")],
            [dict(good, kind="command")],
            [dict(good, kind="withdrawal", value="")],
            [dict(good, turn=3), good],
            {"events": []},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                extract_direction(messages, interpret=lambda _: json.dumps(payload))
        self.assertTrue(extract_direction(messages, interpret=lambda _: "[]").pending)

    def test_interpreter_cannot_reverse_the_two_sides_of_a_correction(self):
        wrong = {"turn": 2, "kind": "decision", "key": "索引", "value": "云端"}
        chat = [ai("索引用云端。"), user("索引不要用云端，改成本地。")]
        with self.assertRaisesRegex(ValueError, "explicit correction"):
            extract_direction(chat, interpret=lambda _: json.dumps([wrong]))

    def test_another_topic_cannot_stand_in_for_a_missing_correction(self):
        events = [
            {"turn": 1, "kind": "decision", "key": "索引", "value": "云端"},
            {"turn": 1, "kind": "decision", "key": "备份", "value": "本地"},
            {"turn": 2, "kind": "decision", "key": "备份", "value": "本地"},
        ]
        for topic in ("索引", ""):
            chat = [user("索引用云端。备份用本地。"), user(f"{topic}不要用云端，改成本地。备份继续用本地。")]
            with (
                self.subTest(topic=topic),
                self.assertRaisesRegex(ValueError, "explicit correction at turn 2"),
            ):
                extract_direction(chat, interpret=lambda _: json.dumps(events))

    def test_interpreter_preserves_both_sides_of_a_cross_topic_swap(self):
        chat = [
            ai("我建议索引用云端。"),
            user("索引不要用云端，改成本地，因为客户经常断网。备份不要用本地，改成云端。"),
        ]
        events = [
            {"turn": 2, "kind": "decision", "key": "索引", "value": "本地"},
            {"turn": 2, "kind": "decision", "key": "备份", "value": "云端"},
        ]
        draft = extract_direction(chat, interpret=lambda _: json.dumps(events))
        self.assertEqual(draft.to_direction(goal="搜索").decisions, {"索引": "本地", "备份": "云端"})
        self.assertEqual(draft.corrections, extract_direction(chat).corrections)
        self.assertEqual(draft.corrections[0].reason, "客户经常断网")
        self.assertEqual(draft.corrections[0].assistant_turn, 1)
        events[0]["rejected"] = "本地"
        with self.assertRaisesRegex(ValueError, "explicit correction"):
            extract_direction(chat, interpret=lambda _: json.dumps(events))

    def test_rejected_value_needs_independent_support_on_another_topic(self):
        events = [
            {"turn": 1, "kind": "decision", "key": "索引", "value": "本地"},
            {"turn": 1, "kind": "decision", "key": "备份", "value": "云端"},
        ]
        correction = "索引不要用云端，改成本地。"
        with self.assertRaisesRegex(ValueError, "explicit correction"):
            extract_direction([user(correction)], interpret=lambda _: json.dumps(events))
        chat = [user(correction + "备份继续用云端。")]
        draft = extract_direction(chat, interpret=lambda _: json.dumps(events))
        self.assertEqual(draft.decisions, {"索引": "本地", "备份": "云端"})

    def test_unnamed_correction_uses_choices_already_updated_in_this_turn(self):
        chat = [user("备份用本地。"), user("索引不要用云端，改成本地。备份改用云端。不要用本地，改成混合。")]
        events = [
            {"turn": 1, "kind": "decision", "key": "备份", "value": "本地"},
            {"turn": 2, "kind": "decision", "key": "索引", "value": "本地"},
            {"turn": 2, "kind": "decision", "key": "备份", "value": "云端"},
            {"turn": 2, "kind": "decision", "key": "索引", "value": "混合"},
        ]
        draft = extract_direction(chat, interpret=lambda _: json.dumps(events))
        self.assertEqual(draft.decisions, {"索引": "混合", "备份": "云端"})
        self.assertEqual(draft.corrections, extract_direction(chat).corrections)

    def test_interpreter_checks_the_order_of_choices_on_a_corrected_topic(self):
        chat = [user("Change storage from cloud to local. Set storage to cloud.")]
        local = {"turn": 1, "kind": "correction", "key": "Storage", "value": "local"}
        cloud = dict(local, kind="decision", value="cloud")
        draft = extract_direction(chat, interpret=lambda _: json.dumps([local, cloud]))
        self.assertEqual(draft.decisions, {"Storage": "cloud"})
        self.assertEqual(draft.corrections[0].rejected, "cloud")
        for events in ([local], [cloud, local], [local, cloud, local]):
            with self.subTest(events=events), self.assertRaisesRegex(ValueError, "explicit correction"):
                extract_direction(chat, interpret=lambda _: json.dumps(events))

    def test_interpreter_cannot_drop_a_withdrawal_after_a_correction(self):
        chat = [user("索引不要用云端，改成本地。撤销索引的限制。")]
        choice = {"turn": 1, "kind": "decision", "key": "索引", "value": "本地"}
        withdrawal = dict(choice, kind="withdrawal", value="")
        with self.assertRaisesRegex(ValueError, "explicit correction"):
            extract_direction(chat, interpret=lambda _: json.dumps([choice]))
        draft = extract_direction(chat, interpret=lambda _: json.dumps([choice, withdrawal]))
        self.assertEqual(draft.decisions, {})
        self.assertEqual(draft.events, extract_direction(chat).events)

    def test_unresolved_topic_needs_a_single_consistent_interpretation(self):
        chat = [ai("云端的索引可以吗？"), user("不要用云端，改成本地。")]
        choice = {"turn": 2, "kind": "decision", "key": "索引", "value": "本地"}
        draft = extract_direction(chat, interpret=lambda _: json.dumps([choice]))
        self.assertEqual(draft.corrections[0].rejected, "云端")
        for value in ("本地", "云端"):
            events = [choice, dict(choice, key="备份", value=value)]
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "explicit correction"):
                extract_direction(chat, interpret=lambda _: json.dumps(events))


if __name__ == "__main__":
    unittest.main()
