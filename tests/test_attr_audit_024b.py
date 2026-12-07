"""0.24b Track-3 生产单测：称呼清洗白名单、风险筛选、归属精审、重绑恢复、中断与开关等价。"""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from entitytrace.attribution import (
    ATTR_AUDIT_AFTER_CHARS,
    ATTR_AUDIT_BATCH,
    ATTR_AUDIT_BEFORE_CHARS,
    ATTR_AUDIT_PROMPT,
    ATTR_AUDIT_PROMPT_VERSION,
    build_attr_audit_tasks,
    build_context_entities_for_fact,
    check_attr_audit_output,
    clean_entity_names_for_verify,
    normalize_attr_audit_item,
    select_attribution_risk_facts,
)
from entitytrace.cli import main as cli_main
from entitytrace.config import Service
from entitytrace.corrections import apply_correction
from entitytrace.describe import build_describe_id, export_describe_run, run_describe
from entitytrace.interrupt import STOP_CONTROLLER
from entitytrace.models import ModelError, RunInterrupted
from entitytrace.pipeline import build_export_bundle
from entitytrace.progress import query_progress
from entitytrace.roster import VERSION as ROSTER_VERSION
from entitytrace.storage import Store
from entitytrace.text import import_text
from entitytrace.util import dumps, utc_now


SERVICES = {
    "discovery": Service(
        name="deepseek",
        provider="deepseek",
        model="deepseek-flash",
        key="k",
        url="https://api.deepseek.com",
    )
}


def _build_attr_db(db_path: Path) -> tuple[Store, str, str]:
    store = Store(db_path)
    txt_path = db_path.parent / "novel.txt"
    text = (
        "第1章 初见\n"
        "金珂站在一旁，对面走来一个圆润白净的小胖子，大家都笑称他小胖子。\n"
        "项明化站在人群中，平通院总兵走出来，目光锐利，身材精瘦。\n"
        "第2章 后续\n"
        "金珂身穿黑色制服，显得干练。\n"
        "项明化身穿军装，神色沉稳。\n"
    )
    txt_path.write_bytes(text.encode("utf-8"))
    source = import_text(store, txt_path)
    run_id = "run-attr-024b-0001"
    ch1_end = text.index("第2章")
    ch1 = {
        "id": "ch1", "start": 0, "end": ch1_end, "heading_end": len("第1章 初见"),
        "body_start": len("第1章 初见"), "title": "第1章 初见", "kind": "chapter",
        "ordinal": 1, "chapter_set_version": "v1", "parent_volume_id": None,
        "address": {"text_version_id": source["id"], "offset_unit": "unicode_code_point", "start": 0, "end": ch1_end},
    }
    ch2 = {
        "id": "ch2", "start": ch1_end, "end": len(text), "heading_end": ch1_end + len("第2章 后续"),
        "body_start": ch1_end + len("第2章 后续"), "title": "第2章 后续", "kind": "chapter",
        "ordinal": 2, "chapter_set_version": "v1", "parent_volume_id": None,
        "address": {"text_version_id": source["id"], "offset_unit": "unicode_code_point", "start": ch1_end, "end": len(text)},
    }
    now = utc_now()
    cfg = {
        "implementation": "test",
        "models": {"discovery": {"provider": "deepseek", "model": "deepseek-flash", "url": "https://api.deepseek.com"}},
        "discovery_concurrency": 2,
        "decision_concurrency": 1,
        "task_chars": 9000,
        "offset_unit": "unicode_code_point",
        "scope": "entity-identity-v2",
        "identity_algorithm": ROSTER_VERSION,
    }
    store.execute(
        "INSERT INTO runs VALUES(?,?,?,?,?,?)",
        (run_id, source["id"], dumps(cfg), dumps({
            "chapters": {"complete": True, "version": "v1"},
            "discovery": {"complete": True},
            "identity": {"complete": True},
        }), now, now),
    )
    store.put(run_id, "chapter", ch1)
    store.put(run_id, "chapter", ch2)

    def _m(mid, eid, surf, pos, ch_id):
        addr = {"text_version_id": source["id"], "offset_unit": "unicode_code_point", "start": pos, "end": pos + len(surf)}
        return {
            "id": mid, "entity_id": eid, "kind": "person", "text": surf,
            "start": pos, "end": pos + len(surf), "chapter_id": ch_id,
            "task_id": "t1", "provisional_kinds": ["person"], "observation_ids": [],
            "evidence": [addr], "link_method": "surface_unique", "link_refs": [],
            "identity_status": "linked_by_roster", "address": addr,
        }

    p_xpz1 = text.index("小胖子")
    p_xpz2 = text.index("小胖子", p_xpz1 + 3)
    m1 = _m("m1", "e_jinke", "金珂", text.index("金珂"), "ch1")
    m2 = _m("m2", "e_jinke", "金珂", text.rindex("金珂"), "ch2")
    m3 = _m("m3", "e_xpz", "小胖子", p_xpz1, "ch1")
    m4 = _m("m4", "e_xpz", "小胖子", p_xpz2, "ch1")
    m5 = _m("m5", "e_xiang", "项明化", text.index("项明化"), "ch1")
    m6 = _m("m6", "e_xiang", "项明化", text.rindex("项明化"), "ch2")
    m7 = _m("m7", "e_zb", "平通院总兵", text.index("平通院总兵"), "ch1")
    mentions = [m1, m2, m3, m4, m5, m6, m7]
    for m in mentions:
        store.put(run_id, "mention", m)

    def _e(eid, name, mlist):
        return {
            "id": eid, "kind": "person", "name": name, "names": [name], "aliases": [name],
            "mention_ids": [x["id"] for x in mlist], "mention_count": len(mlist),
            "start": mlist[0]["start"], "first_chapter_id": mlist[0]["chapter_id"],
            "identity_status": "linked_by_roster", "link_methods": {"surface_unique": len(mlist)},
        }

    roster_out = {
        "id": "roster-output",
        "start": 0,
        "entities": [
            _e("e_jinke", "金珂", [m1, m2]),
            _e("e_xpz", "小胖子", [m3, m4]),
            _e("e_xiang", "项明化", [m5, m6]),
            _e("e_zb", "平通院总兵", [m7]),
        ],
        "mentions": mentions,
        "reviews": [],
        "roster_summary": {"entities": 4},
        "ambiguous_surfaces": [],
    }
    store.put(run_id, "roster_output", roster_out)
    build_export_bundle(store, run_id)
    return store, run_id, text


class _FakeAttrModels:
    def __init__(self, handler):
        self.services = SERVICES
        self.handler = handler
        self.calls: list[dict] = []

    def generate(self, system, state, stage, validate, max_tokens=8000, temperature=None):
        idx = len(self.calls)
        self.calls.append({"stage": stage, "state": state})
        val = self.handler(stage, state, idx)
        validate(val)
        return val, f"req-attr-{idx}"


class AttrAudit024bTests(unittest.TestCase):
    def tearDown(self):
        STOP_CONTROLLER.reset()

    def test_01_cleaning_possessive_whitelist_keeps_wo_tangge(self):
        cleaned, filt = clean_entity_names_for_verify(
            "e_ying",
            "应星决",
            "person",
            {"应星决": 300, "堂哥": 18, "我堂哥": 2, "我的堂哥": 1, "无关杂词": 1},
            other_main_name_totals={"卫三": ("e_wei", 10000)},
        )
        self.assertIn("应星决", cleaned)
        self.assertIn("堂哥", cleaned)
        self.assertIn("我堂哥", cleaned)
        self.assertIn("我的堂哥", cleaned)
        filt_surfs = {x["surface"] for x in filt}
        self.assertNotIn("我堂哥", filt_surfs)
        self.assertNotIn("我的堂哥", filt_surfs)
        self.assertIn("无关杂词", filt_surfs)

    def test_02_cleaning_english_possessive_whitelist(self):
        cleaned, filt = clean_entity_names_for_verify(
            "e_eliz",
            "Elizabeth",
            "person",
            {"Elizabeth": 400, "Lizzy": 50, "my Lizzy": 1, "her Lizzy": 1, "random butler": 1},
        )
        self.assertIn("my Lizzy", cleaned)
        self.assertIn("her Lizzy", cleaned)
        filt_surfs = {x["surface"] for x in filt}
        self.assertNotIn("my Lizzy", filt_surfs)
        self.assertIn("random butler", filt_surfs)

    def test_03_cleaning_still_filters_cross_entity_conflicts_and_heterogeneous_noise(self):
        # 项明化含 卫三/解语曼 跨实体主名冲突
        cleaned, filt = clean_entity_names_for_verify(
            "e_xiang",
            "项明化",
            "person",
            {"项明化": 485, "卫三": 1, "解语曼": 1},
            other_main_name_totals={"卫三": ("e_wei", 10182), "解语曼": ("e_xie", 200)},
        )
        self.assertEqual(cleaned, ["项明化"])
        filt_map = {x["surface"]: x["filter_reason"] for x in filt}
        self.assertEqual(filt_map["卫三"], "cross_entity_main_name_conflict")
        self.assertEqual(filt_map["解语曼"], "cross_entity_main_name_conflict")

        # 治疗舱含 治疗箱 异构噪声（不同尾字）
        c2, f2 = clean_entity_names_for_verify(
            "e_pod", "治疗舱", "object", {"治疗舱": 32, "治疗箱": 1},
        )
        self.assertEqual(c2, ["治疗舱"])
        self.assertEqual([x["surface"] for x in f2], ["治疗箱"])

    def test_04_wo_tangge_does_not_trigger_r2(self):
        text = "应星决坐在那里。我堂哥头发挺好的，大家都这么说。\n"
        cleaned, filt = clean_entity_names_for_verify(
            "e_ying", "应星决", "person", {"应星决": 300, "堂哥": 18, "我堂哥": 2},
        )
        q = "我堂哥头发挺好的"
        fact = {"id": "f1", "entity_id": "e_ying", "quote": q, "start": text.index(q), "end": text.index(q) + len(q)}
        risk = select_attribution_risk_facts(
            [fact],
            entity_kinds={"e_ying": "person"},
            entity_main_names={"e_ying": "应星决"},
            cleaned_names_by_eid={"e_ying": cleaned},
            filtered_aliases_by_eid={"e_ying": [x["surface"] for x in filt]},
            mentions_by_kind_sorted={"person": [(0, 3, "e_ying", "应星决", "应星决")]},
            text=text,
        )
        self.assertNotIn("R2", risk.get("f1", []))
        self.assertNotIn("f1", risk)

    def test_05_select_risk_facts_r1_r2_r3_and_safe_bypass(self):
        text = (
            "项明化站在门外，平通院总兵目光锐利，身材精瘦。\n"
            "项明化身穿黑甲。\n"
            "治疗箱打开了。\n"
        )
        q_r1 = "目光锐利，身材精瘦"
        q_safe = "项明化身穿黑甲"
        q_r2 = "治疗箱打开了"
        f_r1 = {"id": "f1", "entity_id": "e_xiang", "quote": q_r1, "start": text.index(q_r1), "end": text.index(q_r1) + len(q_r1)}
        f_r3 = {"id": "f2", "entity_id": "e_zb", "quote": q_r1, "start": text.index(q_r1), "end": text.index(q_r1) + len(q_r1)}
        f_safe = {"id": "f3", "entity_id": "e_xiang", "quote": q_safe, "start": text.index(q_safe), "end": text.index(q_safe) + len(q_safe)}
        f_r2 = {"id": "f4", "entity_id": "e_pod", "quote": q_r2, "start": text.index(q_r2), "end": text.index(q_r2) + len(q_r2)}

        risk = select_attribution_risk_facts(
            [f_r1, f_r3, f_safe, f_r2],
            entity_kinds={"e_xiang": "person", "e_zb": "person", "e_pod": "object"},
            entity_main_names={"e_xiang": "项明化", "e_zb": "平通院总兵", "e_pod": "治疗舱"},
            cleaned_names_by_eid={"e_xiang": ["项明化"], "e_zb": ["平通院总兵"], "e_pod": ["治疗舱"]},
            filtered_aliases_by_eid={"e_xiang": [], "e_zb": [], "e_pod": ["治疗箱"]},
            mentions_by_kind_sorted={
                "person": [
                    (text.index("项明化"), text.index("项明化") + 3, "e_xiang", "项明化", "项明化"),
                    (text.index("平通院总兵"), text.index("平通院总兵") + 5, "e_zb", "平通院总兵", "平通院总兵"),
                ],
                "object": [],
            },
            text=text,
        )
        self.assertIn("R1", risk["f1"])
        self.assertIn("R3", risk["f1"])
        self.assertIn("R3", risk["f2"])
        self.assertNotIn("f3", risk)
        self.assertIn("R2", risk["f4"])

    def test_06_build_context_entities_orders_target_first_then_distance(self):
        mentions = [
            (10, 12, "e_far", "远甲", "远甲"),
            (80, 82, "e_near", "近乙", "近乙"),
            (95, 97, "e_tgt", "目标", "目标"),
        ]
        fact = {"entity_id": "e_tgt", "start": 100, "end": 110}
        ctx = build_context_entities_for_fact(fact, same_kind_mentions_sorted=mentions)
        self.assertEqual([c["name"] for c in ctx], ["目标", "近乙", "远甲"])
        self.assertTrue(ctx[0]["is_target"])
        self.assertFalse(ctx[1]["is_target"])

    def test_07_build_attr_audit_tasks_sorted_by_content_key_batch_10(self):
        text = "甲" * 600 + "目光锐利" + "乙" * 600
        pos = 600
        facts = [
            {
                "id": f"f{i:03d}",
                "entity_id": f"e{i % 3}",
                "facet": "face" if i % 2 == 0 else "costume",
                "value": f"值{i:02d}",
                "quote": "目光锐利",
                "start": pos + (14 - i) % 5,
                "end": pos + (14 - i) % 5 + 4,
            }
            for i in reversed(range(15))
        ]
        risk_map = {f["id"]: ["R1"] for f in facts}
        tasks = build_attr_audit_tasks(
            "did-1", facts, risk_map=risk_map,
            entity_kinds={"e0": "person", "e1": "person", "e2": "person"},
            cleaned_names_by_eid={"e0": ["甲"], "e1": ["乙"], "e2": ["丙"]},
            mentions_by_kind_sorted={"person": []}, text=text, batch_size=ATTR_AUDIT_BATCH,
        )
        self.assertEqual(len(tasks), 2)
        self.assertEqual(len(tasks[0]["state"]["items"]), 10)
        self.assertEqual(len(tasks[1]["state"]["items"]), 5)
        expected_order = sorted(
            facts,
            key=lambda f: (
                int(f["start"]),
                int(f["end"]),
                str(f["entity_id"]),
                str(f["facet"]),
                str(f["value"]),
                str(f["quote"]),
                str(f["id"]),
            ),
        )
        self.assertEqual(
            tasks[0]["fact_ids"] + tasks[1]["fact_ids"],
            [f["id"] for f in expected_order],
        )
        self.assertEqual(len(tasks[0]["state"]["items"][0]["before"]), ATTR_AUDIT_BEFORE_CHARS)
        self.assertEqual(len(tasks[0]["state"]["items"][0]["after"]), ATTR_AUDIT_AFTER_CHARS)

    def test_08_check_and_normalize_attr_audit_output(self):
        with self.assertRaises(ModelError):
            check_attr_audit_output({})
        check_attr_audit_output({"items": [{"id": "A1", "actual_subject": "平通院总兵", "verdict": "drop", "reason": "wrong_entity"}]})
        d = normalize_attr_audit_item({"actual_subject": "平通院总兵", "verdict": "drop", "reason": "other"}, risk_reasons=["R1"])
        self.assertEqual(d["verdict"], "drop")
        self.assertEqual(d["reason"], "wrong_entity")
        k_miss = normalize_attr_audit_item(None, risk_reasons=["R1"])
        self.assertEqual(k_miss["verdict"], "keep")
        self.assertIsNone(k_miss["reason"])
        k_bad = normalize_attr_audit_item({"verdict": "maybe"}, risk_reasons=["R2"])
        self.assertEqual(k_bad["verdict"], "keep")

    def test_09_prompt_contains_four_protections_and_version(self):
        self.assertEqual(ATTR_AUDIT_PROMPT_VERSION, "attr-audit-v1")
        self.assertIn("群体", ATTR_AUDIT_PROMPT)
        self.assertIn("子地点", ATTR_AUDIT_PROMPT)
        self.assertIn("绰号", ATTR_AUDIT_PROMPT)
        self.assertIn("R2", ATTR_AUDIT_PROMPT)
        self.assertIn("actual_subject", ATTR_AUDIT_PROMPT)

    def test_10_build_describe_id_with_attr_audit_switch(self):
        base = build_describe_id(20, ["person"], ["e1"], "r1", "deepseek", "deepseek-flash")
        off = build_describe_id(20, ["person"], ["e1"], "r1", "deepseek", "deepseek-flash", attr_audit=0)
        on = build_describe_id(20, ["person"], ["e1"], "r1", "deepseek", "deepseek-flash", attr_audit=1)
        self.assertEqual(base, off)
        self.assertNotEqual(base, on)
        with self.assertRaises(ValueError):
            build_describe_id(20, ["person"], ["e1"], "r1", "deepseek", "deepseek-flash", attr_audit=False)  # type: ignore[arg-type]

    def test_11_api_default_zero_no_attribution_audit_keys(self):
        with tempfile.TemporaryDirectory() as td:
            store, run_id, _ = _build_attr_db(Path(td) / "a.sqlite3")
            try:
                def handler(stage, state, idx):
                    if stage == "describe-d1":
                        return {"facts": [{"entity_id": "e_xiang", "facet": "face", "value": "目光锐利", "quote": "目光锐利", "source": "narration"}], "events": []}
                    raise AssertionError(f"unexpected {stage}")
                res = run_describe(store, run_id, services=SERVICES, models=_FakeAttrModels(handler), kinds="person")
                self.assertEqual(res["attr_audit"], 0)
                self.assertNotIn("attribution_audit", res["document"])
                self.assertNotIn("attr_audit", res["document"]["stats"])
                self.assertNotIn("attr_audit_dropped", res["counts"])
            finally:
                store.close()

    def test_12_attr_audit_drops_wrong_entity_and_excludes_from_facts_and_stages(self):
        with tempfile.TemporaryDirectory() as td:
            store, run_id, _ = _build_attr_db(Path(td) / "a.sqlite3")
            try:
                def handler(stage, state, idx):
                    if stage == "describe-d1":
                        text = state.get("text", "")
                        facts = []
                        if "目光锐利" in text:
                            facts.append({"entity_id": "e_xiang", "facet": "face", "value": "目光锐利", "quote": "目光锐利", "source": "narration"})
                        if "项明化身穿军装" in text:
                            facts.append({"entity_id": "e_xiang", "facet": "costume", "value": "军装", "quote": "项明化身穿军装", "source": "narration"})
                        return {"facts": facts, "events": []}
                    if stage == "describe-attr-audit":
                        return {"items": [
                            {"id": it["id"], "actual_subject": "平通院总兵", "verdict": "drop", "reason": "wrong_entity"}
                            for it in state["items"]
                        ]}
                    return {}

                res = run_describe(store, run_id, services=SERVICES, models=_FakeAttrModels(handler), kinds="person", attr_audit=1)
                doc = res["document"]
                self.assertEqual(res["counts"]["attr_audit_dropped"], 1)
                self.assertIn("attribution_audit", doc)
                dropped = doc["attribution_audit"]["dropped"]
                self.assertEqual(len(dropped), 1)
                self.assertEqual(
                    set(dropped[0].keys()),
                    {"actual_subject", "chapter_id", "end", "entity_id", "fact_id", "quote", "risk_reasons", "start"},
                )
                self.assertEqual(dropped[0]["actual_subject"], "平通院总兵")
                self.assertEqual(dropped[0]["quote"], "目光锐利")
                xiang = next(e for e in doc["entities"] if e["entity_id"] == "e_xiang")
                self.assertEqual([f["quote"] for f in xiang["facts"]], ["项明化身穿军装"])
                self.assertEqual([f["quote"] for st in xiang["stages"] for f in st["facts"]], ["项明化身穿军装"])
                self.assertEqual(
                    set(doc["stats"]["attr_audit"].keys()),
                    {"audited", "cached", "dropped", "enabled", "requests", "risk_items", "safe_bypassed"},
                )
                self.assertEqual(doc["stats"]["attr_audit"]["risk_items"], 1)
                self.assertEqual(doc["stats"]["attr_audit"]["safe_bypassed"], 1)
                self.assertEqual(doc["stats"]["attr_audit"]["dropped"], 1)
            finally:
                store.close()

    def test_13_attr_audit_invalid_output_keeps_all_facts(self):
        with tempfile.TemporaryDirectory() as td:
            store, run_id, _ = _build_attr_db(Path(td) / "a.sqlite3")
            try:
                def handler(stage, state, idx):
                    if stage == "describe-d1":
                        return {"facts": [{"entity_id": "e_xiang", "facet": "face", "value": "目光锐利", "quote": "目光锐利", "source": "narration"}], "events": []}
                    if stage == "describe-attr-audit":
                        raise ModelError("invalid json")
                    return {}
                res = run_describe(store, run_id, services=SERVICES, models=_FakeAttrModels(handler), kinds="person", attr_audit=1)
                doc = res["document"]
                self.assertEqual(doc["attribution_audit"]["dropped"], [])
                xiang = next(e for e in doc["entities"] if e["entity_id"] == "e_xiang")
                self.assertEqual(len(xiang["facts"]), 1)
            finally:
                store.close()

    def test_14_rebind_reverts_audit_drop_for_touched_entity_and_keeps_untouched_drop(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, run_id, _ = _build_attr_db(root / "a.sqlite3")
            try:
                def handler(stage, state, idx):
                    if stage == "describe-d1":
                        text = state.get("text", "")
                        facts = []
                        if "圆润白净的小胖子" in text:
                            facts.append({"entity_id": "e_jinke", "facet": "build", "value": "圆润白净", "quote": "圆润白净的小胖子", "source": "narration"})
                        if "金珂身穿黑色制服" in text:
                            facts.append({"entity_id": "e_jinke", "facet": "costume", "value": "黑色制服", "quote": "金珂身穿黑色制服", "source": "narration"})
                        if "目光锐利" in text:
                            facts.append({"entity_id": "e_xiang", "facet": "face", "value": "目光锐利", "quote": "目光锐利", "source": "narration"})
                        return {"facts": facts, "events": []}
                    if stage == "describe-attr-audit":
                        out = []
                        for it in state["items"]:
                            if "小胖子" in it["quote"]:
                                out.append({"id": it["id"], "actual_subject": "小胖子", "verdict": "drop", "reason": "wrong_entity"})
                            elif "目光锐利" in it["quote"]:
                                out.append({"id": it["id"], "actual_subject": "平通院总兵", "verdict": "drop", "reason": "wrong_entity"})
                            else:
                                out.append({"id": it["id"], "actual_subject": "目标", "verdict": "keep", "reason": None})
                        return {"items": out}
                    return {}

                out_orig = root / "orig.json"
                res = run_describe(store, run_id, services=SERVICES, models=_FakeAttrModels(handler), kinds="person", attr_audit=1, out=out_orig)
                did = res["describe_id"]
                self.assertEqual(len(res["document"]["attribution_audit"]["dropped"]), 2)

                # 零更正两次重绑原始字节全等
                rb0_a, rb0_b = root / "rb0_a.json", root / "rb0_b.json"
                export_describe_run(store, did, out=rb0_a, rebind_corrections=True)
                export_describe_run(store, did, out=rb0_b, rebind_corrections=True)
                self.assertEqual(out_orig.read_bytes(), rb0_a.read_bytes())
                self.assertEqual(rb0_a.read_bytes(), rb0_b.read_bytes())

                # 合并 小胖子 -> 金珂：金珂被更正触及，其审计 drop 恢复；项明化未触及，其审计 drop 保留
                rev0 = build_export_bundle(store, run_id)["result"]["result_revision"]
                c_rec = apply_correction(
                    store, run_id, "merge", {"target_entity_id": "e_jinke", "merged_entity_id": "e_xpz"},
                    source="user", expect_revision=rev0, output_root=root / "out",
                )
                doc_merged = export_describe_run(store, did, rebind_corrections=True)
                self.assertEqual(doc_merged["rebind_summary"]["attr_audit_reverted"], 1)
                jinke = next(e for e in doc_merged["entities"] if e["entity_id"] == "e_jinke")
                self.assertIn("圆润白净的小胖子", [f["quote"] for f in jinke["facts"]])
                # 项明化的错归仍保持在 dropped
                remaining_drops = doc_merged["attribution_audit"]["dropped"]
                self.assertEqual(len(remaining_drops), 1)
                self.assertEqual(remaining_drops[0]["entity_id"], "e_xiang")
                self.assertEqual(doc_merged["stats"]["attr_audit"]["dropped"], 1)

                # 逆序撤回后原始字节复原
                rev1 = build_export_bundle(store, run_id)["result"]["result_revision"]
                apply_correction(
                    store, run_id, "revoke", {"correction_id": c_rec["correction_id"]},
                    source="user", expect_revision=rev1, output_root=root / "out",
                )
                out_revoked = root / "revoked.json"
                export_describe_run(store, did, out=out_revoked, rebind_corrections=True)
                self.assertEqual(out_orig.read_bytes(), out_revoked.read_bytes())
            finally:
                store.close()

    def test_15_attr_audit_works_with_verify_1_and_does_not_alter_verify_payload(self):
        with tempfile.TemporaryDirectory() as td:
            store, run_id, _ = _build_attr_db(Path(td) / "a.sqlite3")
            try:
                verify_payloads = []
                def handler(stage, state, idx):
                    if stage == "describe-d1":
                        return {"facts": [{"entity_id": "e_xiang", "facet": "face", "value": "目光锐利", "quote": "目光锐利", "source": "narration"}], "events": []}
                    if stage == "describe-verify":
                        verify_payloads.append(state)
                        return {"verdicts": [{"id": it["id"], "value": it["value"], "verdict": "keep", "reason": None} for it in state["items"]]}
                    if stage == "describe-event-verify":
                        return {"verdicts": []}
                    if stage == "describe-attr-audit":
                        return {"items": [{"id": it["id"], "actual_subject": "平通院总兵", "verdict": "drop", "reason": "wrong_entity"} for it in state["items"]]}
                    return {}

                run_describe(store, run_id, services=SERVICES, models=_FakeAttrModels(handler), kinds="person", verify=1, attr_audit=0)
                run_describe(store, run_id, services=SERVICES, models=_FakeAttrModels(handler), kinds="person", verify=1, attr_audit=1)
                self.assertEqual(len(verify_payloads), 2)
                self.assertEqual(verify_payloads[0], verify_payloads[1])
            finally:
                store.close()

    def test_16_interrupt_during_attr_audit_exits_2_and_resumes_with_accumulated_wall(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "a.sqlite3"
            store, run_id, _ = _build_attr_db(db_path)
            store.close()
            cfg_path = root / "cfg.env"
            cfg_path.write_text("DEEPSEEK_API_KEY=k\n", encoding="utf-8")

            class _InterruptAuditModels:
                def __init__(self, store_arg, run_id_arg, inv_arg, svcs, *args, **kwargs):
                    self.services = svcs

                def generate(self, system, state, stage, validate, max_tokens=8000, temperature=None):
                    if stage == "describe-attr-audit":
                        STOP_CONTROLLER.request_stop("test", grace_seconds=1.0)
                        raise RunInterrupted("interrupted in attr_audit")
                    if stage == "describe-d1":
                        val = {"facts": [{"entity_id": "e_xiang", "facet": "face", "value": "目光锐利", "quote": "目光锐利", "source": "narration"}], "events": []}
                    else:
                        val = {"items": []}
                    validate(val)
                    return val, "req-int"

            out_buf, err_buf = io.StringIO(), io.StringIO()
            clean_env = {k: v for k, v in os.environ.items() if not k.startswith(("DEEPSEEK_", "TYPESAFE_", "ENTITYTRACE_"))}
            with patch.dict(os.environ, clean_env, clear=True), \
                 patch("entitytrace.describe.Models", _InterruptAuditModels), \
                 contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc = cli_main([
                    "describe", run_id, "--db", str(db_path), "--config", str(cfg_path),
                    "--views", "1", "--verify", "0", "--persistence", "0",
                    "--entity-scope", "0", "--attr-audit", "1",
                    "--kinds", "person", "--concurrency", "1",
                ])
            self.assertEqual(rc, 2, out_buf.getvalue() + err_buf.getvalue())
            env_doc = json.loads(out_buf.getvalue().strip())
            self.assertEqual(env_doc["error"]["category"], "interrupted")
            self.assertTrue(env_doc["resume"]["resumable"])
            prog = query_progress(db_path, env_doc["describe_id"])
            by_name = {s["name"]: s for s in prog["stages"]}
            self.assertIn("attr_audit", by_name)
            self.assertEqual(by_name["attr_audit"]["total"], 1)
            self.assertEqual(by_name["attr_audit"]["completed"], 0)
            self.assertEqual(by_name["attr_audit"]["remaining"], 1)

    def test_17_zero_risk_facts_runs_zero_audit_requests(self):
        with tempfile.TemporaryDirectory() as td:
            store, run_id, _ = _build_attr_db(Path(td) / "a.sqlite3")
            try:
                def handler(stage, state, idx):
                    if stage == "describe-d1":
                        return {"facts": [{"entity_id": "e_xiang", "facet": "costume", "value": "军装", "quote": "项明化身穿军装", "source": "narration"}], "events": []}
                    raise AssertionError(f"should not call {stage}")
                models = _FakeAttrModels(handler)
                res = run_describe(store, run_id, services=SERVICES, models=models, kinds="person", attr_audit=1)
                self.assertEqual(res["attr_audit_tasks"], 0)
                self.assertEqual(res["document"]["stats"]["attr_audit"]["risk_items"], 0)
                self.assertEqual(res["document"]["stats"]["attr_audit"]["safe_bypassed"], 1)
                self.assertEqual(res["document"]["stats"]["attr_audit"]["dropped"], 0)
            finally:
                store.close()

    def test_18_resume_skips_completed_attr_audit_batches(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, run_id, _ = _build_attr_db(root / "a.sqlite3")
            try:
                calls: list[str] = []
                def handler(stage, state, idx):
                    calls.append(stage)
                    if stage == "describe-d1":
                        return {"facts": [{"entity_id": "e_xiang", "facet": "face", "value": "目光锐利", "quote": "目光锐利", "source": "narration"}], "events": []}
                    if stage == "describe-attr-audit":
                        return {"items": [{"id": it["id"], "actual_subject": "平通院总兵", "verdict": "drop", "reason": "wrong_entity"} for it in state["items"]]}
                    return {}
                out1, out2 = root / "a1.json", root / "a2.json"
                run_describe(store, run_id, services=SERVICES, models=_FakeAttrModels(handler), kinds="person", attr_audit=1, out=out1)
                self.assertEqual(calls.count("describe-attr-audit"), 1)
                calls.clear()
                run_describe(store, run_id, services=SERVICES, models=_FakeAttrModels(handler), kinds="person", attr_audit=1, out=out2)
                self.assertEqual(calls, [])
                self.assertEqual(out1.read_bytes(), out2.read_bytes())
            finally:
                store.close()

    def test_19_build_attr_audit_tasks_state_byte_identical_across_describe_ids(self):
        text = "甲" * 400 + "身穿黑衣，目光锐利" + "乙" * 400
        pos = 400
        # 故意构造同区间 [pos, pos+9) 双 facet 事实，且在两个 describe_id 下事实 id 字典序完全相反
        base_contents = [
            {"entity_id": "e1", "facet": "costume", "value": "黑衣", "quote": "身穿黑衣，目光锐利", "start": pos, "end": pos + 9},
            {"entity_id": "e1", "facet": "face", "value": "目光锐利", "quote": "身穿黑衣，目光锐利", "start": pos, "end": pos + 9},
            {"entity_id": "e2", "facet": "face", "value": "目光锐利", "quote": "身穿黑衣，目光锐利", "start": pos, "end": pos + 9},
            {"entity_id": "e1", "facet": "build", "value": "瘦削", "quote": "身穿黑衣", "start": pos, "end": pos + 4},
        ]
        did_a = "describe-id-alpha-aaaa"
        did_b = "describe-id-beta-bbbb"
        ids_a = ["zzz_a1", "mmm_a2", "aaa_a3", "kkk_a4"]
        ids_b = ["aaa_b1", "mmm_b2", "zzz_b3", "bbb_b4"]
        facts_a = [{**c, "id": fid} for c, fid in zip(base_contents, ids_a)]
        facts_b = [{**c, "id": fid} for c, fid in zip(base_contents, ids_b)]
        risk_a = {f["id"]: ["R1"] for f in facts_a}
        risk_b = {f["id"]: ["R1"] for f in facts_b}

        tasks_a = build_attr_audit_tasks(
            did_a, facts_a, risk_map=risk_a,
            entity_kinds={"e1": "person", "e2": "person"},
            cleaned_names_by_eid={"e1": ["甲"], "e2": ["乙"]},
            mentions_by_kind_sorted={"person": [(pos - 10, pos - 9, "e1", "甲", "甲")]},
            text=text, batch_size=ATTR_AUDIT_BATCH,
        )
        tasks_b = build_attr_audit_tasks(
            did_b, list(reversed(facts_b)), risk_map=risk_b,
            entity_kinds={"e1": "person", "e2": "person"},
            cleaned_names_by_eid={"e1": ["甲"], "e2": ["乙"]},
            mentions_by_kind_sorted={"person": [(pos - 10, pos - 9, "e1", "甲", "甲")]},
            text=text, batch_size=ATTR_AUDIT_BATCH,
        )
        self.assertEqual(len(tasks_a), len(tasks_b))
        bytes_a = [dumps(t["state"]).encode("utf-8") for t in tasks_a]
        bytes_b = [dumps(t["state"]).encode("utf-8") for t in tasks_b]
        self.assertEqual(bytes_a, bytes_b)
        for raw in bytes_a:
            for forbidden in (did_a, did_b, *ids_a, *ids_b):
                self.assertNotIn(forbidden.encode("utf-8"), raw)

    def test_20_cli_attr_audit_default_0_and_opt_in_1(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "a.sqlite3"
            store, run_id, _ = _build_attr_db(db_path)
            store.close()
            cfg_path = root / "cfg.env"
            cfg_path.write_text("DEEPSEEK_API_KEY=k\n", encoding="utf-8")

            class _CliAttrFake:
                stages_seen: list[str] = []
                def __init__(self, store_arg, run_id_arg, inv_arg, svcs, *args, **kwargs):
                    self.services = svcs
                def generate(self, system, state, stage, validate, max_tokens=8000, temperature=None):
                    type(self).stages_seen.append(stage)
                    if stage == "describe-d1":
                        val = {"facts": [{"entity_id": "e_xiang", "facet": "face", "value": "目光锐利", "quote": "目光锐利", "source": "narration"}], "events": []}
                    elif stage == "describe-entity-scope":
                        val = {"items": [{"id": e["id"], "entity_scope": "individual", "subtype": "unique_entity", "reason": "ok"} for e in state["entities"]]}
                    elif stage == "describe-attr-audit":
                        val = {"items": [{"id": i["id"], "actual_subject": "平通院总兵", "verdict": "drop", "reason": "wrong_entity"} for i in state["items"]]}
                    elif stage == "describe-persistence":
                        val = {"items": [{"id": i["id"], "label": "trait"} for i in state["items"]]}
                    else:
                        val = {"items": []}
                    validate(val)
                    return val, "req-cli-aa"

            clean_env = {k: v for k, v in os.environ.items() if not k.startswith(("DEEPSEEK_", "TYPESAFE_", "ENTITYTRACE_"))}
            out0, err0 = io.StringIO(), io.StringIO()
            _CliAttrFake.stages_seen = []
            with patch.dict(os.environ, clean_env, clear=True), \
                 patch("entitytrace.describe.Models", _CliAttrFake), \
                 contextlib.redirect_stdout(out0), contextlib.redirect_stderr(err0):
                rc0 = cli_main([
                    "describe", run_id, "--db", str(db_path), "--config", str(cfg_path),
                    "--views", "1", "--verify", "0", "--persistence", "0",
                    "--entity-scope", "0", "--kinds", "person", "--concurrency", "1",
                ])
            self.assertEqual(rc0, 0, err0.getvalue())
            rec0 = json.loads(out0.getvalue().strip())
            self.assertEqual(rec0["attr_audit"], 0)
            self.assertNotIn("describe-attr-audit", _CliAttrFake.stages_seen)

            out1, err1 = io.StringIO(), io.StringIO()
            _CliAttrFake.stages_seen = []
            with patch.dict(os.environ, clean_env, clear=True), \
                 patch("entitytrace.describe.Models", _CliAttrFake), \
                 contextlib.redirect_stdout(out1), contextlib.redirect_stderr(err1):
                rc1 = cli_main([
                    "describe", run_id, "--db", str(db_path), "--config", str(cfg_path),
                    "--views", "1", "--verify", "0", "--persistence", "0",
                    "--entity-scope", "0", "--attr-audit", "1", "--kinds", "person", "--concurrency", "1",
                ])
            self.assertEqual(rc1, 0, err1.getvalue())
            rec1 = json.loads(out1.getvalue().strip())
            self.assertEqual(rec1["attr_audit"], 1)
            self.assertIn("describe-attr-audit", _CliAttrFake.stages_seen)


if __name__ == "__main__":
    unittest.main()
