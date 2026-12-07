"""0.24b Track-2 生产单测：泛类／品类实体标记（entity-scope-v1、回退、重绑、中断与开关等价）。"""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import entitytrace.entity_scope as es_mod
from entitytrace.cli import main as cli_main
from entitytrace.config import Service
from entitytrace.corrections import apply_correction
from entitytrace.describe import build_describe_id, export_describe_run, run_describe
from entitytrace.entity_scope import (
    ENTITY_SCOPE_BATCH,
    ENTITY_SCOPE_PROMPT_VERSION,
    build_entity_scope_tasks,
    check_entity_scope_output,
    extract_entity_scope_features,
    fallback_entity_scope,
    normalize_entity_scope_item,
)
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


def _build_scope_db(db_path: Path) -> tuple[Store, str, str]:
    store = Store(db_path)
    txt_path = db_path.parent / "novel.txt"
    text = (
        "第1章 初遇\n"
        "沈墨身穿黑衣，手握青霜剑，又掏出一台光脑。\n"
        "第2章 交易\n"
        "林川身穿白衣，手里也有一台光脑，张三也拿着光脑，李四又买了一台光脑。\n"
        "青霜剑发出寒光。\n"
    )
    txt_path.write_bytes(text.encode("utf-8"))
    source = import_text(store, txt_path)
    run_id = "run-scope-024b-0001"
    ch1_end = text.index("第2章")
    ch1 = {
        "id": "ch1", "start": 0, "end": ch1_end, "heading_end": len("第1章 初遇"),
        "body_start": len("第1章 初遇"), "title": "第1章 初遇", "kind": "chapter",
        "ordinal": 1, "chapter_set_version": "v1", "parent_volume_id": None,
        "address": {"text_version_id": source["id"], "offset_unit": "unicode_code_point", "start": 0, "end": ch1_end},
    }
    ch2 = {
        "id": "ch2", "start": ch1_end, "end": len(text), "heading_end": ch1_end + len("第2章 交易"),
        "body_start": ch1_end + len("第2章 交易"), "title": "第2章 交易", "kind": "chapter",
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

    def _m(mid, eid, surf, pos, ch_id, kind):
        addr = {"text_version_id": source["id"], "offset_unit": "unicode_code_point", "start": pos, "end": pos + len(surf)}
        return {
            "id": mid, "entity_id": eid, "kind": kind, "text": surf,
            "start": pos, "end": pos + len(surf), "chapter_id": ch_id,
            "task_id": "t1", "provisional_kinds": [kind], "observation_ids": [],
            "evidence": [addr], "link_method": "surface_unique", "link_refs": [],
            "identity_status": "linked_by_roster", "address": addr,
        }

    m1 = _m("m1", "e_shen", "沈墨", text.index("沈墨"), "ch1", "person")
    m2 = _m("m2", "e_sword", "青霜剑", text.index("青霜剑"), "ch1", "object")
    m3 = _m("m3", "e_sword", "青霜剑", text.rindex("青霜剑"), "ch2", "object")
    p_gn1 = text.index("光脑")
    p_gn2 = text.index("光脑", p_gn1 + 2)
    p_gn3 = text.index("光脑", p_gn2 + 2)
    m4 = _m("m4", "e_gn", "光脑", p_gn1, "ch1", "object")
    m5 = _m("m5", "e_gn", "光脑", p_gn2, "ch2", "object")
    m6 = _m("m6", "e_gn", "光脑", p_gn3, "ch2", "object")
    m7 = _m("m7", "e_lin", "林川", text.index("林川"), "ch2", "person")
    mentions = [m1, m2, m3, m4, m5, m6, m7]
    for m in mentions:
        store.put(run_id, "mention", m)

    def _e(eid, kind, name, mlist):
        return {
            "id": eid, "kind": kind, "name": name, "names": [name], "aliases": [name],
            "mention_ids": [x["id"] for x in mlist], "mention_count": len(mlist),
            "start": mlist[0]["start"], "first_chapter_id": mlist[0]["chapter_id"],
            "identity_status": "linked_by_roster", "link_methods": {"surface_unique": len(mlist)},
        }

    roster_out = {
        "id": "roster-output",
        "start": 0,
        "entities": [
            _e("e_shen", "person", "沈墨", [m1]),
            _e("e_lin", "person", "林川", [m7]),
            _e("e_sword", "object", "青霜剑", [m2, m3]),
            _e("e_gn", "object", "光脑", [m4, m5, m6]),
        ],
        "mentions": mentions,
        "reviews": [],
        "roster_summary": {"entities": 4},
        "ambiguous_surfaces": [],
    }
    store.put(run_id, "roster_output", roster_out)
    # 写入一条 roster-c1 任务用于验证 c1_proper_ratio
    c1_res = {
        "entities": [
            {"mention_ids": ["m2", "m3"], "surface_types": {"青霜剑": "proper_name"}},
            {"mention_ids": ["m4", "m5", "m6"], "surface_types": {"光脑": "common_noun"}},
        ]
    }
    store.execute(
        "INSERT INTO tasks VALUES(?,?,?,?,?,?,?,?)",
        (run_id, "t_c1_1", "roster-c1", 0, len(text), "completed", dumps(c1_res), None),
    )
    build_export_bundle(store, run_id)
    return store, run_id, text


class _FakeScopeModels:
    def __init__(self, handler):
        self.services = SERVICES
        self.handler = handler
        self.calls: list[dict] = []

    def generate(self, system, state, stage, validate, max_tokens=8000, temperature=None):
        idx = len(self.calls)
        self.calls.append({"stage": stage, "state": state})
        val = self.handler(stage, state, idx)
        validate(val)
        return val, f"req-scope-{idx}"


class EntityScope024bTests(unittest.TestCase):
    def tearDown(self):
        STOP_CONTROLLER.reset()

    def test_01_no_gdet_in_production_module(self):
        self.assertFalse(hasattr(es_mod, "classify_scope_det"))
        self.assertFalse(hasattr(es_mod, "G_DET"))

    def test_02_extract_features_deterministic_and_bounded(self):
        text = "甲" * 300 + "光脑" + "乙" * 300 + "光脑" + "丙" * 300
        spans = [(300 + i * 5, 302 + i * 5, "光脑") for i in range(10)]
        ent = {"entity_id": "e1", "kind": "object", "name": "光脑"}
        facts = [
            {"facet": "holder", "value": "张三、李四"},
            {"facet": "holder", "value": "王五"},
            {"facet": "holder", "value": "未知"},
        ]
        feat_a = extract_entity_scope_features(
            ent, facts=facts, c1_proper_ratio=0.23456,
            mention_spans=list(reversed(spans)), text=text,
            same_name_fragments=2, clean_names=["光脑", "旧光脑"],
        )
        feat_b = extract_entity_scope_features(
            ent, facts=list(reversed(facts)), c1_proper_ratio=0.23456,
            mention_spans=spans, text=text,
            same_name_fragments=2, clean_names=["光脑", "旧光脑"],
        )
        self.assertEqual(feat_a, feat_b)
        self.assertEqual(feat_a["c1_proper_ratio"], 0.2346)
        self.assertEqual(feat_a["distinct_holders"], 3)
        self.assertEqual(feat_a["holder_samples"], ["张三", "李四", "王五"])
        self.assertEqual(feat_a["mention_count"], 10)
        self.assertEqual(len(feat_a["sample_contexts"]), 5)

    def test_03_build_tasks_batches_of_20_and_sorted_by_id(self):
        feats = [
            {
                "id": f"e{i:03d}", "kind": "object", "name": f"物{i}",
                "clean_names": [f"物{i}"], "c1_proper_ratio": 0.5,
                "distinct_holders": 0, "holder_samples": [],
                "same_name_fragments": 1, "mention_count": 2,
                "sample_contexts": ["片段"],
            }
            for i in reversed(range(25))
        ]
        tasks = build_entity_scope_tasks("did-1", feats, batch_size=ENTITY_SCOPE_BATCH)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(len(tasks[0]["state"]["entities"]), 20)
        self.assertEqual(len(tasks[1]["state"]["entities"]), 5)
        self.assertEqual(tasks[0]["entity_ids"][0], "e000")
        self.assertEqual(tasks[1]["entity_ids"][-1], "e024")
        # 顺序无关幂等
        tasks2 = build_entity_scope_tasks("did-1", list(reversed(feats)), batch_size=ENTITY_SCOPE_BATCH)
        self.assertEqual([t["id"] for t in tasks], [t["id"] for t in tasks2])

    def test_04_check_and_normalize_valid_and_fallback(self):
        with self.assertRaises(ModelError):
            check_entity_scope_output(["not-dict"])  # type: ignore[arg-type]
        with self.assertRaises(ModelError):
            check_entity_scope_output({"items": "bad"})
        check_entity_scope_output({"items": [{"id": "e1"}]})

        ok_ind = normalize_entity_scope_item(
            {"id": "e1", "entity_scope": "individual", "subtype": "generic_item", "reason": "独有" * 80},
            kind="object",
        )
        self.assertEqual(ok_ind["entity_scope"], "individual")
        self.assertEqual(ok_ind["entity_scope_detail"]["subtype"], "unique_entity")
        self.assertEqual(ok_ind["entity_scope_detail"]["source"], "llm")
        self.assertEqual(len(ok_ind["entity_scope_detail"]["reason"]), 120)

        ok_gen = normalize_entity_scope_item(
            {"id": "e2", "entity_scope": "generic_category", "subtype": "bad_sub", "reason": "品类"},
            kind="ability",
        )
        self.assertEqual(ok_gen["entity_scope"], "generic_category")
        self.assertEqual(ok_gen["entity_scope_detail"]["subtype"], "generic_concept")

        fb_missing = normalize_entity_scope_item(None, kind="object")
        self.assertEqual(fb_missing, fallback_entity_scope())
        fb_invalid = normalize_entity_scope_item({"entity_scope": "unknown"}, kind="object")
        self.assertEqual(fb_invalid["entity_scope"], "individual")
        self.assertEqual(fb_invalid["entity_scope_detail"]["source"], "fallback")

    def test_05_build_describe_id_switches_and_validation(self):
        base_id = build_describe_id(20, ["person"], ["e1"], "r1", "deepseek", "deepseek-flash")
        zero_id = build_describe_id(
            20, ["person"], ["e1"], "r1", "deepseek", "deepseek-flash",
            entity_scope=0, attr_audit=0,
        )
        self.assertEqual(base_id, zero_id)
        on_id = build_describe_id(
            20, ["person"], ["e1"], "r1", "deepseek", "deepseek-flash",
            entity_scope=1, attr_audit=0,
        )
        self.assertNotEqual(base_id, on_id)
        with self.assertRaises(ValueError):
            build_describe_id(20, ["person"], ["e1"], "r1", "deepseek", "deepseek-flash", entity_scope=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_describe_id(20, ["person"], ["e1"], "r1", "deepseek", "deepseek-flash", entity_scope=2)

    def test_06_api_default_zero_no_new_keys_and_no_scope_calls(self):
        with tempfile.TemporaryDirectory() as td:
            store, run_id, _ = _build_scope_db(Path(td) / "s.sqlite3")
            try:
                def handler(stage, state, idx):
                    if stage == "describe-d1":
                        return {"facts": [{"entity_id": "e_shen", "facet": "costume", "value": "黑衣", "quote": "身穿黑衣", "source": "narration"}], "events": []}
                    raise AssertionError(f"unexpected stage {stage}")

                models = _FakeScopeModels(handler)
                res = run_describe(store, run_id, services=SERVICES, models=models, kinds="person,object")
                doc = res["document"]
                self.assertEqual(res["entity_scope"], 0)
                self.assertNotIn("entity_scope", doc["stats"])
                self.assertNotIn("generic_entities", res["counts"])
                for ent in doc["entities"]:
                    self.assertNotIn("entity_scope", ent)
                    self.assertNotIn("entity_scope_detail", ent)
            finally:
                store.close()

    def test_07_entity_scope_enabled_tags_without_altering_existing_fields(self):
        with tempfile.TemporaryDirectory() as td:
            store, run_id, _ = _build_scope_db(Path(td) / "s.sqlite3")
            try:
                def handler(stage, state, idx):
                    if stage == "describe-d1":
                        return {"facts": [{"entity_id": "e_shen", "facet": "costume", "value": "黑衣", "quote": "身穿黑衣", "source": "narration"}], "events": []}
                    if stage == "describe-entity-scope":
                        items = []
                        for e in state["entities"]:
                            if e["name"] == "光脑":
                                items.append({"id": e["id"], "entity_scope": "generic_category", "subtype": "generic_item", "reason": "多人持有通用品类"})
                            else:
                                items.append({"id": e["id"], "entity_scope": "individual", "subtype": "unique_entity", "reason": "特定个体"})
                        return {"items": items}
                    raise AssertionError(f"unexpected stage {stage}")

                res0 = run_describe(store, run_id, services=SERVICES, models=_FakeScopeModels(handler), kinds="person,object", entity_scope=0)
                res1 = run_describe(store, run_id, services=SERVICES, models=_FakeScopeModels(handler), kinds="person,object", entity_scope=1)
                self.assertEqual(res1["entity_scope"], 1)
                self.assertEqual(res1["counts"]["generic_entities"], 1)
                doc0, doc1 = res0["document"], res1["document"]
                self.assertEqual([e["entity_id"] for e in doc0["entities"]], [e["entity_id"] for e in doc1["entities"]])
                by_id = {e["entity_id"]: e for e in doc1["entities"]}
                self.assertEqual(by_id["e_gn"]["entity_scope"], "generic_category")
                self.assertEqual(by_id["e_gn"]["entity_scope_detail"]["subtype"], "generic_item")
                self.assertEqual(by_id["e_sword"]["entity_scope"], "individual")
                self.assertEqual(by_id["e_shen"]["entity_scope"], "individual")
                self.assertEqual(
                    set(doc1["stats"]["entity_scope"].keys()),
                    {"cached", "enabled", "entities", "fallback", "generic", "individual", "requests"},
                )
                self.assertEqual(doc1["stats"]["entity_scope"]["generic"], 1)
                self.assertEqual(doc1["stats"]["entity_scope"]["individual"], 3)
                self.assertEqual(doc1["stats"]["entity_scope"]["fallback"], 0)
            finally:
                store.close()

    def test_08_c1_proper_ratio_computed_into_scope_payload(self):
        with tempfile.TemporaryDirectory() as td:
            store, run_id, _ = _build_scope_db(Path(td) / "s.sqlite3")
            try:
                captured = []
                def handler(stage, state, idx):
                    if stage == "describe-d1":
                        return {"facts": [], "events": []}
                    if stage == "describe-entity-scope":
                        captured.extend(state["entities"])
                        return {"items": [{"id": e["id"], "entity_scope": "individual", "subtype": "unique_entity", "reason": "ok"} for e in state["entities"]]}
                    return {"items": []}

                run_describe(store, run_id, services=SERVICES, models=_FakeScopeModels(handler), kinds="person,object", entity_scope=1)
                by_id = {e["id"]: e for e in captured}
                self.assertEqual(by_id["e_sword"]["c1_proper_ratio"], 1.0)
                self.assertEqual(by_id["e_gn"]["c1_proper_ratio"], 0.0)
            finally:
                store.close()

    def test_09_invalid_model_output_falls_back_to_individual_without_abort(self):
        with tempfile.TemporaryDirectory() as td:
            store, run_id, _ = _build_scope_db(Path(td) / "s.sqlite3")
            try:
                def handler(stage, state, idx):
                    if stage == "describe-d1":
                        return {"facts": [], "events": []}
                    if stage == "describe-entity-scope":
                        raise ModelError("bad json")
                    return {}

                res = run_describe(store, run_id, services=SERVICES, models=_FakeScopeModels(handler), kinds="person,object", entity_scope=1)
                doc = res["document"]
                self.assertEqual(doc["stats"]["entity_scope"]["fallback"], len(doc["entities"]))
                for ent in doc["entities"]:
                    self.assertEqual(ent["entity_scope"], "individual")
                    self.assertEqual(ent["entity_scope_detail"]["source"], "fallback")
            finally:
                store.close()

    def test_10_missing_item_in_batch_falls_back_only_for_missing_entity(self):
        with tempfile.TemporaryDirectory() as td:
            store, run_id, _ = _build_scope_db(Path(td) / "s.sqlite3")
            try:
                def handler(stage, state, idx):
                    if stage == "describe-d1":
                        return {"facts": [], "events": []}
                    if stage == "describe-entity-scope":
                        # 故意只返回 e_gn，漏掉其余实体
                        return {"items": [{"id": "e_gn", "entity_scope": "generic_category", "subtype": "generic_item", "reason": "泛类"}]}
                    return {}

                res = run_describe(store, run_id, services=SERVICES, models=_FakeScopeModels(handler), kinds="person,object", entity_scope=1)
                doc = res["document"]
                by_id = {e["entity_id"]: e for e in doc["entities"]}
                self.assertEqual(by_id["e_gn"]["entity_scope"], "generic_category")
                self.assertEqual(by_id["e_gn"]["entity_scope_detail"]["source"], "llm")
                self.assertEqual(by_id["e_sword"]["entity_scope"], "individual")
                self.assertEqual(by_id["e_sword"]["entity_scope_detail"]["source"], "fallback")
                self.assertEqual(doc["stats"]["entity_scope"]["fallback"], 3)
            finally:
                store.close()

    def test_11_rebind_reuses_stored_scope_and_fallbacks_new_entity(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, run_id, _ = _build_scope_db(root / "s.sqlite3")
            try:
                def handler(stage, state, idx):
                    if stage == "describe-d1":
                        return {"facts": [
                            {"entity_id": "e_gn", "facet": "color_material", "value": "金属", "quote": "光脑", "source": "narration"},
                            {"entity_id": "e_sword", "facet": "visual_effect", "value": "寒光", "quote": "青霜剑发出寒光", "source": "narration"},
                        ], "events": []}
                    if stage == "describe-entity-scope":
                        return {"items": [
                            {"id": e["id"], "entity_scope": "generic_category" if e["id"] == "e_gn" else "individual",
                             "subtype": "generic_item" if e["id"] == "e_gn" else "unique_entity", "reason": "r"}
                            for e in state["entities"]
                        ]}
                    return {}

                res = run_describe(store, run_id, services=SERVICES, models=_FakeScopeModels(handler), kinds="person,object", entity_scope=1)
                did = res["describe_id"]
                rev0 = build_export_bundle(store, run_id)["result"]["result_revision"]
                # 拆分 m6 到新实体（无已存 entity_scope 判定）
                apply_correction(
                    store, run_id, "assign", {"mention_id": "m6", "target": "new"},
                    source="user", expect_revision=rev0, output_root=root / "out",
                )
                doc_re = export_describe_run(store, did, rebind_corrections=True)
                by_id = {e["entity_id"]: e for e in doc_re["entities"]}
                self.assertEqual(by_id["e_gn"]["entity_scope"], "generic_category")
                self.assertEqual(by_id["e_gn"]["entity_scope_detail"]["source"], "llm")
                self.assertEqual(by_id["e_sword"]["entity_scope"], "individual")
                self.assertEqual(by_id["e_sword"]["entity_scope_detail"]["source"], "llm")
            finally:
                store.close()

    def test_12_interrupt_during_entity_scope_exits_2_and_progress_reports_stage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "s.sqlite3"
            store, run_id, _ = _build_scope_db(db_path)
            store.close()
            cfg_path = root / "cfg.env"
            cfg_path.write_text("DEEPSEEK_API_KEY=k\n", encoding="utf-8")

            class _InterruptScopeModels:
                def __init__(self, store_arg, run_id_arg, inv_arg, svcs, *args, **kwargs):
                    self.services = svcs

                def generate(self, system, state, stage, validate, max_tokens=8000, temperature=None):
                    if stage == "describe-entity-scope":
                        STOP_CONTROLLER.request_stop("test", grace_seconds=1.0)
                        raise RunInterrupted("interrupted in entity_scope")
                    if stage == "describe-persistence":
                        val = {"items": [{"id": i["id"], "label": "trait"} for i in state["items"]]}
                    else:
                        val = {"facts": [], "events": []}
                    validate(val)
                    return val, "req-int"

            out_buf, err_buf = io.StringIO(), io.StringIO()
            clean_env = {k: v for k, v in os.environ.items() if not k.startswith(("DEEPSEEK_", "TYPESAFE_", "ENTITYTRACE_"))}
            with patch.dict(os.environ, clean_env, clear=True), \
                 patch("entitytrace.describe.Models", _InterruptScopeModels), \
                 contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc = cli_main([
                    "describe", run_id, "--db", str(db_path),
                    "--config", str(cfg_path),
                    "--views", "1", "--verify", "0", "--persistence", "0",
                    "--entity-scope", "1", "--attr-audit", "0",
                    "--kinds", "person,object", "--concurrency", "1",
                ])
            self.assertEqual(rc, 2, out_buf.getvalue() + err_buf.getvalue())
            env_doc = json.loads(out_buf.getvalue().strip())
            self.assertEqual(env_doc["error"]["category"], "interrupted")
            self.assertTrue(env_doc["resume"]["resumable"])
            prog = query_progress(db_path, env_doc["describe_id"])
            by_name = {s["name"]: s for s in prog["stages"]}
            self.assertIn("entity_scope", by_name)
            self.assertEqual(by_name["entity_scope"]["total"], 1)
            self.assertEqual(by_name["entity_scope"]["completed"], 0)
            self.assertEqual(by_name["entity_scope"]["remaining"], 1)

    def test_13_resume_skips_completed_entity_scope_batch_and_replay_bytes_identical(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, run_id, _ = _build_scope_db(root / "s.sqlite3")
            try:
                calls: list[str] = []
                def handler(stage, state, idx):
                    calls.append(stage)
                    if stage == "describe-d1":
                        return {"facts": [], "events": []}
                    if stage == "describe-entity-scope":
                        return {"items": [{"id": e["id"], "entity_scope": "individual", "subtype": "unique_entity", "reason": "ok"} for e in state["entities"]]}
                    return {}

                out1, out2 = root / "o1.json", root / "o2.json"
                r1 = run_describe(store, run_id, services=SERVICES, models=_FakeScopeModels(handler), kinds="person,object", entity_scope=1, out=out1)
                self.assertEqual(calls.count("describe-entity-scope"), 1)
                calls.clear()
                r2 = run_describe(store, run_id, services=SERVICES, models=_FakeScopeModels(handler), kinds="person,object", entity_scope=1, out=out2)
                self.assertEqual(calls, [])
                self.assertEqual(r1["describe_id"], r2["describe_id"])
                self.assertEqual(out1.read_bytes(), out2.read_bytes())
            finally:
                store.close()

    def test_14_cli_entity_scope_default_1_and_override_0(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "s.sqlite3"
            store, run_id, _ = _build_scope_db(db_path)
            store.close()
            cfg_path = root / "cfg.env"
            cfg_path.write_text("DEEPSEEK_API_KEY=k\n", encoding="utf-8")

            class _CliFake:
                stages_seen: list[str] = []
                def __init__(self, store_arg, run_id_arg, inv_arg, svcs, *args, **kwargs):
                    self.services = svcs
                def generate(self, system, state, stage, validate, max_tokens=8000, temperature=None):
                    type(self).stages_seen.append(stage)
                    if stage == "describe-entity-scope":
                        val = {"items": [{"id": e["id"], "entity_scope": "individual", "subtype": "unique_entity", "reason": "ok"} for e in state["entities"]]}
                    elif stage == "describe-persistence":
                        val = {"items": [{"id": i["id"], "label": "trait"} for i in state["items"]]}
                    elif stage == "describe-attr-audit":
                        val = {"items": [{"id": i["id"], "actual_subject": "目标", "verdict": "keep", "reason": None} for i in state["items"]]}
                    else:
                        val = {"facts": [], "events": []}
                    validate(val)
                    return val, "req"

            clean_env = {k: v for k, v in os.environ.items() if not k.startswith(("DEEPSEEK_", "TYPESAFE_", "ENTITYTRACE_"))}
            out0, err0 = io.StringIO(), io.StringIO()
            _CliFake.stages_seen = []
            with patch.dict(os.environ, clean_env, clear=True), \
                 patch("entitytrace.describe.Models", _CliFake), \
                 contextlib.redirect_stdout(out0), contextlib.redirect_stderr(err0):
                rc = cli_main([
                    "describe", run_id, "--db", str(db_path), "--config", str(cfg_path),
                    "--views", "1", "--verify", "0", "--persistence", "0",
                    "--entity-scope", "0", "--attr-audit", "0", "--kinds", "person", "--concurrency", "1",
                ])
            self.assertEqual(rc, 0, err0.getvalue())
            rec0 = json.loads(out0.getvalue().strip())
            self.assertEqual(rec0["entity_scope"], 0)
            self.assertNotIn("describe-entity-scope", _CliFake.stages_seen)

            out1, err1 = io.StringIO(), io.StringIO()
            _CliFake.stages_seen = []
            with patch.dict(os.environ, clean_env, clear=True), \
                 patch("entitytrace.describe.Models", _CliFake), \
                 contextlib.redirect_stdout(out1), contextlib.redirect_stderr(err1):
                rc1 = cli_main([
                    "describe", run_id, "--db", str(db_path), "--config", str(cfg_path),
                    "--views", "1", "--verify", "0", "--persistence", "0",
                    "--attr-audit", "0", "--kinds", "person", "--concurrency", "1",
                ])
            self.assertEqual(rc1, 0, err1.getvalue())
            rec1 = json.loads(out1.getvalue().strip())
            self.assertEqual(rec1["entity_scope"], 1)
            self.assertIn("describe-entity-scope", _CliFake.stages_seen)

    def test_15_prompt_version_constant(self):
        self.assertEqual(ENTITY_SCOPE_PROMPT_VERSION, "entity-scope-v1")

    def test_16_build_describe_id_switch_combinations_frozen(self):
        base_kwargs = dict(
            provider="deepseek",
            model="deepseek-flash",
            views=3,
            entities_per_request=4,
            verify=1,
        )
        # persistence=0
        self.assertEqual(
            build_describe_id(20, ["person"], ["e1"], "r1", persistence=0, entity_scope=0, attr_audit=0, **base_kwargs),
            "09837b05ab1f28d4762886af976afc9ef891cf48fa775f8a1e36788af10d6a60",
        )
        self.assertEqual(
            build_describe_id(20, ["person"], ["e1"], "r1", persistence=0, entity_scope=1, attr_audit=0, **base_kwargs),
            "3263ada2c54d5f4d80ca32c27b5ae45a58f2e9005b1d09e2c2e5bd6344e46801",
        )
        self.assertEqual(
            build_describe_id(20, ["person"], ["e1"], "r1", persistence=0, entity_scope=0, attr_audit=1, **base_kwargs),
            "ef47f5eef641e611ba050a7a8f22abc73db14b0d4c5ce03a4dc61c412218a85e",
        )
        self.assertEqual(
            build_describe_id(20, ["person"], ["e1"], "r1", persistence=0, entity_scope=1, attr_audit=1, **base_kwargs),
            "3461dade9d951f65a09734a7cd8a908daf36f3ac8dc65a820919c901fb461c4e",
        )
        # persistence=1
        self.assertEqual(
            build_describe_id(20, ["person"], ["e1"], "r1", persistence=1, entity_scope=0, attr_audit=0, **base_kwargs),
            "b9a9e5e1724885c64286c8bdea73e65e8e7b9dbb60dfc4140cabd1f4f94470b5",
        )
        self.assertEqual(
            build_describe_id(20, ["person"], ["e1"], "r1", persistence=1, entity_scope=1, attr_audit=0, **base_kwargs),
            "8d123d0999f0ef4a35a4176dd4a9a000a4b6f14d1eb0819687c86b92c9dc56d2",
        )
        self.assertEqual(
            build_describe_id(20, ["person"], ["e1"], "r1", persistence=1, entity_scope=0, attr_audit=1, **base_kwargs),
            "4728c2377473a6a90ac7d4446f6b7591853827b8daa1f4bde27ce7d1adfc8eff",
        )
        self.assertEqual(
            build_describe_id(20, ["person"], ["e1"], "r1", persistence=1, entity_scope=1, attr_audit=1, **base_kwargs),
            "31d70f88a47c8de977fa6d61d6d63f6edd836ee6d8291eb066ca277b08876b7a",
        )

    def test_17_normalize_entity_scope_subtype_compatibility(self):
        for st in ("generic_item", "species_or_material", "generic_concept"):
            res = normalize_entity_scope_item(
                {"id": "e1", "entity_scope": st, "subtype": "", "reason": "子类型直填"},
                kind="object",
            )
            self.assertEqual(res["entity_scope"], "generic_category")
            self.assertEqual(res["entity_scope_detail"]["subtype"], st)
            self.assertEqual(res["entity_scope_detail"]["source"], "llm")
            self.assertEqual(res["entity_scope_detail"]["reason"], "子类型直填")
        res_u = normalize_entity_scope_item(
            {"id": "e2", "entity_scope": "unique_entity", "subtype": "generic_item", "reason": "独有"},
            kind="object",
        )
        self.assertEqual(res_u["entity_scope"], "individual")
        self.assertEqual(res_u["entity_scope_detail"]["subtype"], "unique_entity")
        self.assertEqual(res_u["entity_scope_detail"]["source"], "llm")

    def test_18_build_entity_scope_tasks_state_byte_identical_across_describe_ids(self):
        feats = [
            {
                "id": f"e{i:03d}", "kind": "object", "name": f"物{i}",
                "clean_names": [f"物{i}"], "c1_proper_ratio": 0.5,
                "distinct_holders": 1, "holder_samples": ["甲"],
                "same_name_fragments": 1, "mention_count": 3,
                "sample_contexts": ["片段"],
            }
            for i in range(25)
        ]
        tasks_a = build_entity_scope_tasks("did-alpha-111", feats, batch_size=ENTITY_SCOPE_BATCH)
        tasks_b = build_entity_scope_tasks("did-beta-222", list(reversed(feats)), batch_size=ENTITY_SCOPE_BATCH)
        self.assertEqual(len(tasks_a), len(tasks_b))
        bytes_a = [dumps(t["state"]).encode("utf-8") for t in tasks_a]
        bytes_b = [dumps(t["state"]).encode("utf-8") for t in tasks_b]
        self.assertEqual(bytes_a, bytes_b)
        for raw in bytes_a:
            self.assertNotIn(b"did-alpha-111", raw)
            self.assertNotIn(b"did-beta-222", raw)


if __name__ == "__main__":
    unittest.main()
