"""0.24b Track-1 生产单测：跨时期人生阶段召回硬化（L1a—L1d + time_jump_before_age）。"""
from __future__ import annotations

import unittest

import entitytrace.life_stages as ls
from entitytrace.describe import build_entity_stages
from entitytrace.life_stages import (
    TRIGGER_SOURCE_LIFE_STAGE,
    TRIGGER_SOURCE_TIME_JUMP,
    detect_narrative_time_jumps,
    infer_life_stage_cuts,
    parse_age_signal,
)


def _mk_fact(fid: str, facet: str, value: str, quote: str, start: int, chapter_id: str, eid: str = "e1") -> dict:
    return {
        "id": fid,
        "entity_id": eid,
        "facet": facet,
        "value": value,
        "quote": quote,
        "start": start,
        "end": start + len(quote),
        "chapter_id": chapter_id,
        "source": "narration",
        "support": 3,
    }


def _build_chapters(chunks: list[tuple[str, str]]) -> tuple[str, list[dict]]:
    text = ""
    chapters: list[dict] = []
    for idx, (title, body) in enumerate(chunks, 1):
        start = len(text)
        heading = f"{title}\n"
        body_start = start + len(heading)
        text += heading + body
        if not text.endswith("\n"):
            text += "\n"
        end = len(text)
        chapters.append({
            "id": f"ch{idx}",
            "kind": "chapter",
            "title": title,
            "start": start,
            "body_start": body_start,
            "end": end,
        })
    return text, chapters


class Track1LifeStagesRecallTests(unittest.TestCase):
    def test_01_l1a_allows_qinian_guoqu_without_le(self):
        txt, chs = _build_chapters([
            ("第1章", "卫三七岁孤儿，穿着破衣。\n"),
            ("第2章", "七年过去，卫三还是那个一贫如洗的卫三，身穿校服。\n"),
        ])
        facts = [
            _mk_fact("f1", "age", "七岁", "七岁孤儿", txt.index("七岁孤儿"), "ch1"),
            _mk_fact("f2", "costume", "校服", "身穿校服", txt.index("身穿校服"), "ch2"),
        ]
        cuts = detect_narrative_time_jumps(facts, [], chs, txt, entity_name="卫三")
        self.assertEqual(len(cuts), 1)
        self.assertEqual(cuts[0]["quote"], "七年过去")
        self.assertEqual(cuts[0]["jump_years"], 7.0)
        self.assertEqual(txt[cuts[0]["start"]:cuts[0]["end"]], "七年过去")

    def test_02_l1a_blocks_flashback_dangnian_qinian_guoqu(self):
        txt, chs = _build_chapters([
            ("第1章", "卫三身穿破衣。\n"),
            ("第2章", "当年离家算来已有七年过去，卫三如今身穿校服。\n"),
        ])
        facts = [
            _mk_fact("f1", "costume", "破衣", "身穿破衣", txt.index("身穿破衣"), "ch1"),
            _mk_fact("f2", "costume", "校服", "身穿校服", txt.index("身穿校服"), "ch2"),
        ]
        cuts = detect_narrative_time_jumps(facts, [], chs, txt, entity_name="卫三")
        self.assertEqual(cuts, [])

    def test_03_l1a_blocks_dialogue_and_hypothetical_time_jump(self):
        txt, chs = _build_chapters([
            ("第1章", "卫三身穿破衣。\n"),
            ("第2章", "“七年过去，你也该懂事了。”卫三身穿蓝衣。\n"),
            ("第3章", "她打算十年过去再回来，卫三身穿黑衣。\n"),
        ])
        facts = [
            _mk_fact("f1", "costume", "破衣", "身穿破衣", txt.index("身穿破衣"), "ch1"),
            _mk_fact("f2", "costume", "蓝衣", "身穿蓝衣", txt.index("身穿蓝衣"), "ch2"),
            _mk_fact("f3", "costume", "黑衣", "身穿黑衣", txt.index("身穿黑衣"), "ch3"),
        ]
        self.assertEqual(detect_narrative_time_jumps(facts, [], chs, txt, entity_name="卫三"), [])

    def test_04_l1b_scans_intermediate_chapter_head_when_relevant(self):
        txt, chs = _build_chapters([
            ("第1章", "卫三七岁孤儿，穿着破衣。\n"),
            ("第2章", "七年过去，卫三还是那个一贫如洗的卫三，每天在垃圾场捡零件。\n"),
            ("第3章", "卫三腹部三道深爪痕，身穿灰色训练服。\n"),
        ])
        facts = [
            _mk_fact("f1", "age", "七岁", "七岁孤儿", txt.index("七岁孤儿"), "ch1"),
            _mk_fact("f2", "feature", "腹部三道深爪痕", "腹部三道深爪痕", txt.index("腹部三道深爪痕"), "ch3"),
        ]
        cuts = detect_narrative_time_jumps(
            facts, [], chs, txt,
            entity_name="卫三",
            entity_names=["卫三"],
            entity_mention_chapters={"ch1", "ch2", "ch3"},
            other_person_names=["金珂", "应星决"],
        )
        self.assertEqual(len(cuts), 1)
        c = cuts[0]
        self.assertEqual(c["quote"], "七年过去")
        self.assertEqual(c["chapter_id"], "ch2")
        self.assertEqual(c["cut_chapter_id"], "ch3")
        self.assertEqual(c["cut_start"], facts[1]["start"])
        self.assertEqual(txt[c["start"]:c["end"]], "七年过去")

    def test_05_l1b_relevance_guard_blocks_unrelated_other_person_chapter(self):
        txt, chs = _build_chapters([
            ("第1章", "卫三身穿破衣。\n"),
            ("第2章", "七年过去，应星决已经在帝国军校成为首席指挥。\n"),
            ("第3章", "卫三身穿蓝衣。\n"),
        ])
        facts = [
            _mk_fact("f1", "costume", "破衣", "身穿破衣", txt.index("身穿破衣"), "ch1"),
            _mk_fact("f2", "costume", "蓝衣", "身穿蓝衣", txt.index("身穿蓝衣"), "ch3"),
        ]
        cuts = detect_narrative_time_jumps(
            facts, [], chs, txt,
            entity_name="卫三",
            entity_names=["卫三"],
            entity_mention_chapters={"ch1", "ch2", "ch3"},
            other_person_names=["应星决"],
        )
        self.assertEqual(cuts, [])

    def test_06_l1b_allows_mention_in_intermediate_ch_first_para_without_other_domination(self):
        txt, chs = _build_chapters([
            ("第1章", "卫三身穿破衣。\n"),
            ("第2章", "十年过去，星际格局已然焕然一新。\n另一边，卫三正蹲在角落修机甲。\n"),
            ("第3章", "卫三身穿蓝衣。\n"),
        ])
        facts = [
            _mk_fact("f1", "costume", "破衣", "身穿破衣", txt.index("身穿破衣"), "ch1"),
            _mk_fact("f2", "costume", "蓝衣", "身穿蓝衣", txt.index("身穿蓝衣"), "ch3"),
        ]
        cuts = detect_narrative_time_jumps(
            facts, [], chs, txt,
            entity_name="卫三",
            entity_names=["卫三"],
            entity_mention_chapters={"ch1", "ch2", "ch3"},
            other_person_names=["应星决"],
        )
        self.assertEqual(len(cuts), 1)
        self.assertEqual(cuts[0]["chapter_id"], "ch2")

    def test_07_l1b_respects_max_gap_8_chapters(self):
        chunks = [("第1章", "卫三身穿破衣。\n")]
        chunks.append(("第2章", "七年过去，卫三依然贫穷。\n"))
        for i in range(3, 10):
            chunks.append((f"第{i}章", "平淡过渡。\n"))
        chunks.append(("第10章", "卫三身穿蓝衣。\n"))
        txt, chs = _build_chapters(chunks)
        facts = [
            _mk_fact("f1", "costume", "破衣", "身穿破衣", txt.index("身穿破衣"), "ch1"),
            _mk_fact("f2", "costume", "蓝衣", "身穿蓝衣", txt.index("身穿蓝衣"), "ch10"),
        ]
        # c2 - c1 = 10 - 1 = 9 > 8 -> 不扫描中间章
        cuts = detect_narrative_time_jumps(facts, [], chs, txt, entity_name="卫三")
        self.assertEqual(cuts, [])

    def test_08_l1c_blocks_comparative_flashback_tongyangde_qisui(self):
        self.assertIsNone(parse_age_signal("七岁", "同样的七岁"))
        self.assertIsNone(parse_age_signal("八岁", "一样的八岁"))

    def test_09_l1c_expanded_context_flashback_blocks_and_present_anchor_preserves(self):
        # 前段含“当年/幼年”，当前段无现时锚词 -> 拦截
        sig_fb = parse_age_signal(
            "七岁",
            "瘦弱的七岁孩子",
            context_before="当年在垃圾星幼年留下的印象太深。\n她想起",
            context_after="，都是小时候的事。",
        )
        self.assertIsNone(sig_fb)

        # 同句含现时锚词“如今” -> 即使前段有“当年”仍放行
        sig_now = parse_age_signal(
            "十七岁",
            "如今已十七岁",
            context_before="当年离开故乡时才七岁。\n她",
            context_after="，个子高了许多。",
        )
        self.assertIsNotNone(sig_now)
        self.assertEqual(sig_now.bucket_low, 1)

    def test_10_l1c_unlocks_monotone_guard_when_late_flashback_filtered(self):
        txt, chs = _build_chapters([
            ("第1章", "卫三是个七岁孤儿。\n"),
            ("第2章", "卫三今年17岁，个子高挑。\n"),
            ("第3章", "当年幼年留下的那个印象太深。\n同样的七岁，如今却物是人非。\n都是小时候的事。\n"),
        ])
        facts = [
            _mk_fact("f1", "age", "七岁", "七岁孤儿", txt.index("七岁孤儿"), "ch1"),
            _mk_fact("f2", "age", "17岁", "今年17岁", txt.index("今年17岁"), "ch2"),
            _mk_fact("f3", "age", "七岁", "同样的七岁", txt.index("同样的七岁"), "ch3"),
        ]
        cuts = infer_life_stage_cuts(facts, [], chs, text=txt)
        self.assertEqual(len(cuts), 1)
        self.assertEqual(cuts[0]["from_stage_bucket"], "child")
        self.assertEqual(cuts[0]["to_stage_bucket"], "teen")

    def test_11_l1c_does_not_cross_chapter_boundary_for_flashback(self):
        txt, chs = _build_chapters([
            ("第1章", "当年幼年受尽苦难。\n"),
            ("第2章", "卫三七岁孤儿。\n"),
            ("第3章", "卫三二十五岁。\n"),
        ])
        facts = [
            _mk_fact("f1", "age", "七岁", "七岁孤儿", txt.index("七岁孤儿"), "ch2"),
            _mk_fact("f2", "age", "二十五岁", "二十五岁", txt.index("二十五岁"), "ch3"),
        ]
        cuts = infer_life_stage_cuts(facts, [], chs, text=txt)
        self.assertEqual(len(cuts), 1)

    def test_12_l1d_blocks_yilai_nianji_baby_misparse_and_prefers_qualitative(self):
        sig = parse_age_signal("年纪高大", "子牙一来年纪高大")
        self.assertIsNotNone(sig)
        self.assertEqual(sig.bucket_low, 4)
        self.assertEqual(sig.bucket_high, 4)
        self.assertEqual(sig.parse_kind, "qualitative_bucket")

        # 单独解析“一来年纪”不应得出 1 岁
        sig2 = parse_age_signal("", "子牙一来年纪高大")
        self.assertIsNotNone(sig2)
        self.assertEqual(sig2.bucket_low, 4)

    def test_13_l1d_vague_youth_still_falls_back_to_quote_numeric(self):
        sig = parse_age_signal("年轻", "那少年才十六岁，生得清秀")
        self.assertIsNotNone(sig)
        self.assertFalse(sig.is_vague)
        self.assertEqual(sig.low, 16.0)
        self.assertEqual(sig.high, 16.0)

    def test_14_time_jump_before_age_deduplicates_double_cut(self):
        txt, chs = _build_chapters([
            ("第1章", "卫三是个七岁孤儿，穿着破衣。\n"),
            ("第2章", "七年过去，卫三还是那个一贫如洗的卫三。\n"),
            ("第3章", "卫三腹部三道深爪痕。\n"),
            ("第4章", "卫三今年17岁，个子高挑。\n"),
            ("第5章", "当年幼年留下的印象太深。\n同样的七岁。\n"),
        ])
        facts = [
            _mk_fact("f1", "age", "七岁", "七岁孤儿", txt.index("七岁孤儿"), "ch1"),
            _mk_fact("f2", "feature", "腹部三道深爪痕", "腹部三道深爪痕", txt.index("腹部三道深爪痕"), "ch3"),
            _mk_fact("f3", "age", "17岁", "今年17岁", txt.index("今年17岁"), "ch4"),
            _mk_fact("f4", "age", "七岁", "同样的七岁", txt.index("同样的七岁"), "ch5"),
        ]
        stages = build_entity_stages(
            "person", facts, [], chs, (0, len(txt)),
            text=txt,
            entity_name="卫三",
            entity_names=["卫三"],
            entity_mention_chapters={"ch1", "ch2", "ch3", "ch4", "ch5"},
        )
        # time_jump_before_age: ch2 七年过去先在 ch3 切开，ch4 17岁被去重，恰为 2 阶段
        self.assertEqual(len(stages), 2)
        self.assertEqual([f["id"] for f in stages[0]["facts"]], ["f1"])
        self.assertEqual([f["id"] for f in stages[1]["facts"]], ["f2", "f3", "f4"])
        self.assertEqual(stages[1]["trigger_events"][0]["trigger_source"], TRIGGER_SOURCE_TIME_JUMP)
        self.assertEqual(stages[1]["trigger_events"][0]["quote"], "七年过去")

    def test_15_l1e_rejected_not_in_production_module(self):
        self.assertFalse(hasattr(ls, "detect_l1e_visual_growth_cuts"))
        self.assertFalse(hasattr(ls, "TRIGGER_SOURCE_VISUAL_ANCHOR"))
        self.assertFalse(hasattr(ls, "parse_visual_age_anchor"))

    def test_16_trigger_summary_preserves_exact_12_keys_for_time_jump(self):
        txt, chs = _build_chapters([
            ("第1章", "卫三七岁孤儿。\n"),
            ("第2章", "七年过去，卫三还在打工。\n"),
            ("第3章", "卫三身穿蓝衣。\n"),
        ])
        facts = [
            _mk_fact("f1", "age", "七岁", "七岁孤儿", txt.index("七岁孤儿"), "ch1"),
            _mk_fact("f2", "costume", "蓝衣", "身穿蓝衣", txt.index("身穿蓝衣"), "ch3"),
        ]
        stages = build_entity_stages(
            "person", facts, [], chs, (0, len(txt)),
            text=txt, entity_name="卫三", entity_names=["卫三"],
        )
        self.assertEqual(len(stages), 2)
        tr = stages[1]["trigger_events"][0]
        self.assertEqual(
            set(tr.keys()),
            {
                "id", "event_type", "value", "quote", "start", "end", "chapter_id",
                "trigger_source", "from_stage_bucket", "to_stage_bucket",
                "source_fact_id", "jump_years",
            },
        )


if __name__ == "__main__":
    unittest.main()
