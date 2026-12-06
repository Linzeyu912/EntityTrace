from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from entitytrace.chapters import (
    check_chapter_numbering,
    classify_non_heading,
    detect_chapters,
    veto_dialogue_heading,
)
from entitytrace.config import Service
from entitytrace.describe import _export_document, _metrics, export_describe_run, run_describe
from entitytrace.storage import Store
from entitytrace.text import import_text
from entitytrace.util import dumps, utc_now


class _StubChapterModels:
    def __init__(self, target_titles: dict[str, str]):
        self.target_titles = target_titles
        self.calls: list[dict] = []

    def generate(self, system, state, stage, validate, max_tokens=4000, temperature=None):
        self.calls.append({"stage": stage, "state": state})
        headings = []
        for cand in state["candidates"]:
            stripped = cand["text"].strip()
            if stripped in self.target_titles:
                headings.append({"id": cand["id"], "kind": self.target_titles[stripped]})
        val = {"headings": headings}
        validate(val)
        return val, f"req-ch-{len(self.calls)}"


class _StubDescribeModels:
    def __init__(self, store: Store, run_id: str, services: dict[str, Service]):
        self.store = store
        self.run_id = run_id
        self.services = services
        self.calls = 0

    def generate(self, system, state, stage, validate, max_tokens=8000, temperature=None):
        self.calls += 1
        if stage == "describe-d1":
            ents = state["entities"]
            text = state["text"]
            facts = []
            for ent in ents:
                if "黑衣" in text:
                    facts.append({
                        "entity_id": ent["entity_id"],
                        "facet": "costume",
                        "value": "黑衣",
                        "quote": "沈墨身穿黑衣走来",
                        "source": "narration",
                    })
            val = {"facts": facts, "events": []}
        elif stage == "describe-verify":
            val = {
                "verdicts": [
                    {"id": it["id"], "value": it["value"], "verdict": "keep", "reason": None}
                    for it in state["items"]
                ]
            }
        elif stage == "describe-event-verify":
            val = {
                "verdicts": [
                    {"id": it["id"], "value": it["value"], "verdict": "keep", "reason": None, "stage_split": False}
                    for it in state["items"]
                ]
            }
        elif stage == "describe-persistence":
            val = {
                "items": [
                    {"id": it["id"], "label": "trait"}
                    for it in state["items"]
                ]
            }
        else:
            raise AssertionError(f"unexpected stage: {stage}")
        validate(val)
        return val, f"req-desc-{self.calls}"


def _build_minimal_roster_db(db_path: Path) -> tuple[Store, str]:
    store = Store(db_path)
    tmp_txt = db_path.parent / "sample.txt"
    text = "第1章 初见\n沈墨身穿黑衣走来，站在桥头。\n第2章 再会\n沈墨依旧一身黑衣，神色沉稳。\n"
    tmp_txt.write_bytes(text.encode("utf-8"))
    source = import_text(store, tmp_txt)
    run_id = "run-stats-test-0001"
    cfg = {
        "implementation": "test",
        "models": {"discovery": {"provider": "deepseek", "model": "deepseek-flash", "url": "https://api.deepseek.com"}},
        "discovery_concurrency": 2,
        "decision_concurrency": 1,
        "task_chars": 9000,
        "offset_unit": "unicode_code_point",
        "scope": "entity-identity-v2",
        "identity_algorithm": "entity-roster-v1",
    }
    now = utc_now()
    ch1_end = text.index("第2章")
    ch1 = {
        "id": "ch1", "start": 0, "end": ch1_end, "heading_end": len("第1章 初见"),
        "body_start": len("第1章 初见"), "title": "第1章 初见", "kind": "chapter",
        "ordinal": 1, "chapter_set_version": "v1", "parent_volume_id": None,
        "address": {"text_version_id": source["id"], "offset_unit": "unicode_code_point", "start": 0, "end": ch1_end},
    }
    ch2 = {
        "id": "ch2", "start": ch1_end, "end": len(text), "heading_end": ch1_end + len("第2章 再会"),
        "body_start": ch1_end + len("第2章 再会"), "title": "第2章 再会", "kind": "chapter",
        "ordinal": 2, "chapter_set_version": "v1", "parent_volume_id": None,
        "address": {"text_version_id": source["id"], "offset_unit": "unicode_code_point", "start": ch1_end, "end": len(text)},
    }
    m1_s = text.index("沈墨")
    m2_s = text.index("沈墨", ch1_end)
    m1 = {
        "id": "m1", "text": "沈墨", "start": m1_s, "end": m1_s + 2,
        "address": {"text_version_id": source["id"], "offset_unit": "unicode_code_point", "start": m1_s, "end": m1_s + 2},
        "chapter_id": "ch1", "task_id": "t1", "provisional_kinds": ["person"], "observation_ids": [],
        "evidence": [{"text_version_id": source["id"], "offset_unit": "unicode_code_point", "start": m1_s, "end": m1_s + 2}],
        "entity_id": "ent1", "link_method": "chapter_local", "link_refs": [],
    }
    m2 = {
        "id": "m2", "text": "沈墨", "start": m2_s, "end": m2_s + 2,
        "address": {"text_version_id": source["id"], "offset_unit": "unicode_code_point", "start": m2_s, "end": m2_s + 2},
        "chapter_id": "ch2", "task_id": "t2", "provisional_kinds": ["person"], "observation_ids": [],
        "evidence": [{"text_version_id": source["id"], "offset_unit": "unicode_code_point", "start": m2_s, "end": m2_s + 2}],
        "entity_id": "ent1", "link_method": "surface_unique", "link_refs": [],
    }
    ent1 = {
        "id": "ent1", "name": "沈墨", "names": ["沈墨"], "aliases": ["沈墨"],
        "mention_ids": ["m1", "m2"], "mention_count": 2, "start": m1_s,
        "first_chapter_id": "ch1", "kind": "person", "identity_status": "linked_by_roster",
        "link_methods": {"chapter_local": 1, "surface_unique": 1},
    }
    state = {
        "chapters": {"complete": True},
        "discovery": {"complete": True},
        "identity": {"complete": True},
    }
    store.execute(
        "INSERT INTO runs VALUES(?,?,?,?,?,?)",
        (run_id, source["id"], dumps(cfg), dumps(state), now, now),
    )
    store.put(run_id, "chapter", ch1)
    store.put(run_id, "chapter", ch2)
    store.put(run_id, "mention", m1)
    store.put(run_id, "mention", m2)
    store.put(run_id, "roster_output", {
        "id": "roster_out",
        "start": 0,
        "entities": [ent1],
        "mentions": [m1, m2],
        "reviews": [],
        "roster_summary": {"entities": 1},
        "ambiguous_surfaces": [],
    })
    return store, run_id


class ChaptersVetoAndStatsTests(unittest.TestCase):
    def test_veto_dialogue_heading_positive_cases(self):
        positives = [
            "　　被区别对待的顾云：“……”",
            "被区别对待的顾云：“……”",
            "张三：“你好”",
            "李四: \"Hello\"",
            "沈墨：……",
            "林舟：——走吧",
            "某人：「嗯」",
            "王五：『好』",
            "赵六：‘是’",
            "甲" * 24 + "：“恰好二十四字说话人”",
        ]
        for line in positives:
            with self.subTest(line=line):
                self.assertTrue(veto_dialogue_heading(line))

    def test_veto_dialogue_heading_negative_and_exempt_cases(self):
        negatives = [
            "第一章：“开始”",
            "第159章：“……”",
            "尾声：重逢",
            "番外：“归来”",
            "上卷：风起",
            "Chapter 1: \"Beginning\"",
            "序言：“缘起”",
            "楔子：——梦醒",
            "顾云：普通标题无引号",
            "甲" * 25 + "：“超过二十四字说话人”",
            "",
            "   ",
        ]
        for line in negatives:
            with self.subTest(line=line):
                self.assertFalse(veto_dialogue_heading(line))

    def test_classify_non_heading_unchanged_for_attribution_dialogue(self):
        # 标注前过滤保持原样，确保既有 chapter-label 缓存键逐字节不变
        self.assertIsNone(classify_non_heading("　　被区别对待的顾云：“……”"))

    def test_detect_chapters_vetoes_dialogue_line_and_records_decision(self):
        novel = (
            "第159章 渡口夜话\n"
            "众人围着渡口议论纷纷。\n"
            "　　被区别对待的顾云：“……”\n"
            "大家忍不住笑出声来。\n"
            "第160章 启程前夜\n"
            "夜色渐深，众人整装待发。\n"
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            txt_p = root / "n.txt"
            txt_p.write_bytes(novel.encode("utf-8"))
            store = Store(root / "db.sqlite3")
            try:
                source = import_text(store, txt_p)
                run_id = "run-veto-1"
                now = utc_now()
                store.execute("INSERT INTO runs VALUES(?,?,?,?,?,?)", (run_id, source["id"], "{}", "{}", now, now))
                models = _StubChapterModels({
                    "第159章 渡口夜话": "chapter",
                    "被区别对待的顾云：“……”": "chapter",
                    "第160章 启程前夜": "chapter",
                })
                out = detect_chapters(store, models, source, run_id, lambda _: None)
                body_chapters = [c for c in out["chapters"] if c["kind"] == "chapter"]
                self.assertEqual(len(body_chapters), 2)
                self.assertEqual([c["title"] for c in body_chapters], ["第159章 渡口夜话", "第160章 启程前夜"])
                self.assertEqual(out["path_counts"]["unnumbered"], 0)
                self.assertEqual(out["issues"], 0)
                self.assertTrue(out["complete"])

                decisions = store.records(run_id, "decision")
                by_res = {d["result"]: d for d in decisions}
                self.assertIn("vetoed_dialogue_line", by_res)
                self.assertEqual(sum(1 for d in decisions if d["result"] == "adopted"), 2)
                self.assertEqual(store.records(run_id, "review"), [])
            finally:
                store.close()

    def test_detect_chapters_does_not_veto_volume_or_extra_kind(self):
        novel = (
            "番外：“归来”\n"
            "这是番外正文内容。\n"
            "第1章 开端\n"
            "这是第一章正文内容。\n"
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            txt_p = root / "n.txt"
            txt_p.write_bytes(novel.encode("utf-8"))
            store = Store(root / "db.sqlite3")
            try:
                source = import_text(store, txt_p)
                run_id = "run-veto-2"
                now = utc_now()
                store.execute("INSERT INTO runs VALUES(?,?,?,?,?,?)", (run_id, source["id"], "{}", "{}", now, now))
                models = _StubChapterModels({
                    "番外：“归来”": "extra",
                    "第1章 开端": "chapter",
                })
                out = detect_chapters(store, models, source, run_id, lambda _: None)
                self.assertEqual([c["kind"] for c in out["chapters"]], ["extra", "chapter"])
            finally:
                store.close()

    def test_sandwiched_unnumbered_chapter_emits_non_blocking_review(self):
        novel = (
            "第1章 起步\n"
            "正文第一段内容。\n"
            "奇怪的无编号正文短句\n"
            "正文第二段内容。\n"
            "第2章 进阶\n"
            "正文第三段内容。\n"
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            txt_p = root / "n.txt"
            txt_p.write_bytes(novel.encode("utf-8"))
            store = Store(root / "db.sqlite3")
            try:
                source = import_text(store, txt_p)
                run_id = "run-sandwich-1"
                now = utc_now()
                store.execute("INSERT INTO runs VALUES(?,?,?,?,?,?)", (run_id, source["id"], "{}", "{}", now, now))
                models = _StubChapterModels({
                    "第1章 起步": "chapter",
                    "奇怪的无编号正文短句": "chapter",
                    "第2章 进阶": "chapter",
                })
                out = detect_chapters(store, models, source, run_id, lambda _: None)
                self.assertTrue(out["complete"])
                self.assertEqual(out["issues"], 0)
                self.assertEqual(out["path_counts"]["unnumbered"], 1)
                reviews = store.records(run_id, "review")
                self.assertEqual(len(reviews), 1)
                rev = reviews[0]
                self.assertEqual(rev["stage"], "chapters")
                self.assertEqual(rev["reason"], "无编号章节夹在连续章号之间：疑似正文行误标")
                self.assertFalse(rev["blocking"])
                self.assertEqual(rev["previous_number"], 1)
                self.assertEqual(rev["current_number"], 2)
                self.assertEqual(len(rev["evidence"]), 3)
                s = rev["range"]["start"]
                e = rev["range"]["end"]
                self.assertEqual(novel[s:e], "奇怪的无编号正文短句")
            finally:
                store.close()

    def test_sandwiched_unnumbered_not_triggered_for_exempt_or_non_consecutive_or_edge(self):
        # 1) 豁免标题语法（番外）不触发
        adopted_exempt = [
            {"start": 0, "end": 4, "title": "第1章 甲", "kind": "chapter"},
            {"start": 20, "end": 26, "title": "番外 归来", "kind": "chapter"},
            {"start": 40, "end": 44, "title": "第2章 乙", "kind": "chapter"},
        ]
        issues, unnumbered = check_chapter_numbering("src1", adopted_exempt, "")
        self.assertEqual(unnumbered, 1)
        self.assertEqual(issues, [])

        # 2) 前后章号不连续（1 与 3）不触发夹心提示（只有跳号提示）
        adopted_gap = [
            {"start": 0, "end": 4, "title": "第1章 甲", "kind": "chapter"},
            {"start": 20, "end": 25, "title": "普通无编号行", "kind": "chapter"},
            {"start": 40, "end": 44, "title": "第3章 丙", "kind": "chapter"},
        ]
        issues_gap, _ = check_chapter_numbering("src1", adopted_gap, "")
        self.assertFalse(any("夹在连续章号之间" in it["reason"] for it in issues_gap))

        # 3) 首章前或末章后的无编号章不触发夹心提示
        adopted_edges = [
            {"start": 0, "end": 5, "title": "普通卷首行", "kind": "chapter"},
            {"start": 20, "end": 24, "title": "第1章 甲", "kind": "chapter"},
            {"start": 40, "end": 45, "title": "普通篇尾行", "kind": "chapter"},
        ]
        issues_edges, unnumbered_edges = check_chapter_numbering("src1", adopted_edges, "")
        self.assertEqual(unnumbered_edges, 2)
        self.assertEqual(issues_edges, [])

        # 4) 前后编号风格不同不触发夹心提示
        adopted_mixed = [
            {"start": 0, "end": 4, "title": "第1章 甲", "kind": "chapter"},
            {"start": 20, "end": 25, "title": "普通无编号行", "kind": "chapter"},
            {"start": 40, "end": 49, "title": "Chapter 2", "kind": "chapter"},
        ]
        issues_mixed, _ = check_chapter_numbering("src1", adopted_mixed, "")
        self.assertEqual(issues_mixed, [])

    def test_describe_stats_key_order_alphabetical_and_byte_equal_across_three_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "stats.sqlite3"
            store, run_id = _build_minimal_roster_db(db_path)
            try:
                svc = {"discovery": Service("deepseek", "https://api.deepseek.com", "k", "deepseek-flash")}
                fake_models = _StubDescribeModels(store, run_id, svc)
                out_first = root / "first.json"
                out_rerun = root / "rerun.json"
                out_rebind = root / "rebind.json"

                r1 = run_describe(
                    store, run_id, services=svc, models=fake_models,
                    top_k=5, kinds=["person"], views=1, verify=1, persistence=1,
                    out=out_first,
                )
                describe_id = r1["describe_id"]

                # 纯缓存复跑
                r2 = run_describe(
                    store, run_id, services=svc, models=fake_models,
                    top_k=5, kinds=["person"], views=1, verify=1, persistence=1,
                    out=out_rerun,
                )
                self.assertEqual(r2["describe_id"], describe_id)

                # 无凭证 --rebind 导出
                export_describe_run(store, describe_id, out=out_rebind, rebind_corrections=True)

                b_first = out_first.read_bytes()
                b_rerun = out_rerun.read_bytes()
                b_rebind = out_rebind.read_bytes()
                self.assertEqual(b_first, b_rerun)
                self.assertEqual(b_first, b_rebind)

                for raw in (b_first, b_rerun, b_rebind):
                    doc = json.loads(raw.decode("utf-8"))
                    self.assertEqual(
                        list(doc["stats"].keys()),
                        ["completion_tokens", "prompt_tokens", "requests", "wall_seconds"],
                    )
            finally:
                store.close()

    def test_metrics_and_export_document_normalize_stats_order(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, run_id = _build_minimal_roster_db(root / "m.sqlite3")
            try:
                m = _metrics(store, run_id, "desc-x", 12.3456)
                self.assertEqual(
                    list(m.keys()),
                    ["completion_tokens", "prompt_tokens", "requests", "wall_seconds"],
                )
                unsorted_stats = {
                    "wall_seconds": 9.5,
                    "requests": 3,
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                }
                doc = _export_document(
                    store, "desc-x", run_id, 5, ["person"], [], unsorted_stats,
                    persona_hints=False,
                )
                self.assertEqual(
                    list(doc["stats"].keys()),
                    ["completion_tokens", "prompt_tokens", "requests", "wall_seconds"],
                )
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
