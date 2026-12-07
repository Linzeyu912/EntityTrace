"""泛类／品类实体标记模块（`describe-entity-scope`）。

区分独有单件／特定个体（`individual`）与泛类／品类／物种／材料／通用概念
（`generic_category`），仅作标记，不改变优先级、Top-K 选取或任何既有字段。
模型输出缺失、非法或 `--rebind` 时无已存判定的实体一律安全回退为
`individual`（`source: "fallback"`）。
"""
from __future__ import annotations

import collections
import json
import re
from typing import Any

from .models import ModelError
from .util import digest

ENTITY_SCOPE_PROMPT_VERSION = "entity-scope-v1"
ENTITY_SCOPE_BATCH = 20

VALID_ENTITY_SCOPES: tuple[str, ...] = ("individual", "generic_category")
VALID_GENERIC_SUBTYPES: tuple[str, ...] = (
    "generic_item",
    "species_or_material",
    "generic_concept",
)
VALID_ENTITY_SUBTYPES: tuple[str, ...] = (
    "unique_entity",
    "generic_item",
    "species_or_material",
    "generic_concept",
)

# 以 0.24a v3 为底严格按方案 §5.4 第 4 条复原（删物种铁律整句、补个体保护句）
ENTITY_SCOPE_PROMPT = """你是一位严谨的小说实体消歧与视觉设定专家。请根据输入的每个实体元信息、通用结构信号与全书抽样原文语境，判断该实体在原著中属于：
1. `individual`（`subtype`: `unique_entity`）：
   - 特定个体人物（`person`）；
   - 特定专有地点、地标、建筑、城市、宗门、星系、特定船只，或文本中反复特指的单一固定剧情场所（`place` 或独有交通工具，即使名称看起来像通用词，只要全书语境特指某一个固定场所即为 `individual`）；
   - **人工打造或唯一存在的独有单件器物**：独一无二的专属神器、法宝、定制载具/机甲、唯一单件道具，或某单一特定人物的固定随身兵器/信物（结合 `distinct_holders` 与 `holder_samples`，若全书语境指向某一位固定人物随身持有的那一件/一对具体人工兵器、书信或单件道具，即使名称是常见兵器名，也判 `individual`；即使先后易主，只要仍是同一件独有单品也判 `individual`）；以及唯一具名宠物/坐骑个体（如某人的专属有名宠物狗或坐骑）；
   - 具体命名的特定功法、秘术、招式、神通或某特定人物的个人笔迹/专属技艺（判 `individual`）。
2. `generic_category`（泛类／品类／物种／材料／通用概念），细分为三类 `subtype`：
   - `generic_item`：可批量生产、多名不同人物各自持有一件（常见 `distinct_holders >= 3` 且无易主，或 `c1_proper_ratio` 很低 / 英文全小写普通名词且跨多人多场景混用）、或代表某一类制式装备/通用器物/通用组件/通用武器品类而非某一件独有单品；
   - `species_or_material`：代表某一类**自然物种、虫兽/灵虫族群、草木菌菇灵药品类、丹药配方品类、矿石金属/骨材/液体材料或生物解剖部位**（可论斤/论颗/论群/论株/论块计量，或属于世界观中的珍稀材料、灵药、丹药、奇虫品类）。被全书反复特指的某一只/一头/一株具体个体（如被某人斩杀或激战的那头妖兽、那株变异体）或某人专属的那一件器物，判 `individual`；只有泛指一类、可论群论颗计量时才判 `species_or_material`。
   - `generic_concept`：泛指性的通用能力维度、普适能量/感官/状态属性（常见大量 `same_name_fragments` 或全书多人共享的通用能力词），或泛指一类非特定场所的通用地理类别。

关键防误杀与分辨原则：
- 区分“人工独有兵器/单件信物”与“物种/材料/丹药品类”：单一英雄随身佩带的兵器（`distinct_holders <= 1`）是 `individual`；而天然物种、菌菇草药、矿石骨材、丹药配方、虫群属于 `species_or_material`。
- 结合全部 `sample_contexts` 与 `c1_proper_ratio`、`en_lowercase_ratio`、`distinct_holders`、`holder_samples`、`same_name_fragments` 综合判断：若英文实体 `name_is_en_lowercase=true` 且 `c1_proper_ratio < 0.25`，代表全书通用工具/物种/部位品类（不可仅因最后一条语境出现特殊剧情用途就改判为独有单品）。

仅输出合法 JSON 对象，格式严格如下（每个输入 id 必须恰好输出一条，不可遗漏）：
{
  "items": [
    {
      "id": "<输入的 id>",
      "entity_scope": "individual 或 generic_category",
      "subtype": "unique_entity | generic_item | species_or_material | generic_concept",
      "reason": "<20字以内依据>"
    }
  ]
}"""


def fallback_entity_scope(reason: str = "") -> dict[str, Any]:
    """统一回退为 individual（绝不引入确定性规则分类器）。"""
    return {
        "entity_scope": "individual",
        "entity_scope_detail": {
            "reason": str(reason or "").strip()[:120],
            "source": "fallback",
            "subtype": "unique_entity",
        },
    }


def check_entity_scope_output(value: dict) -> None:
    """校验顶层结构；单条内容非法或缺失在规范化阶段逐实体回退，不阻断整批。"""
    if not isinstance(value, dict):
        raise ModelError("泛类标记输出不是 JSON 对象")
    items = value.get("items")
    if not isinstance(items, list):
        raise ModelError("泛类标记输出缺少 items 数组")
    for item in items:
        if not isinstance(item, dict):
            raise ModelError("泛类标记输出条目不是 JSON 对象")


def normalize_entity_scope_item(raw: dict[str, Any] | None, *, kind: str = "") -> dict[str, Any]:
    """校验并规范化单条实体泛类输出；兼容模型把子类型填入 entity_scope；缺失或非法时回退 individual + source=fallback。"""
    if not isinstance(raw, dict):
        return fallback_entity_scope()
    scope = str(raw.get("entity_scope") or "").strip()
    subtype = str(raw.get("subtype") or "").strip()
    reason = str(raw.get("reason") or "").strip()[:120]

    if scope in VALID_GENERIC_SUBTYPES:
        subtype = scope
        scope = "generic_category"
    elif scope == "unique_entity":
        scope = "individual"
        subtype = "unique_entity"

    if scope not in VALID_ENTITY_SCOPES:
        return fallback_entity_scope()
    if scope == "individual":
        subtype = "unique_entity"
    elif subtype not in VALID_GENERIC_SUBTYPES:
        subtype = "generic_concept" if kind in ("ability", "place") else "generic_item"

    return {
        "entity_scope": scope,
        "entity_scope_detail": {
            "reason": reason,
            "source": "llm",
            "subtype": subtype,
        },
    }


def compute_c1_proper_ratios(
    store,
    run_id: str,
    mention_to_eid: dict[str, str],
) -> tuple[dict[str, float | None], dict[str, int]]:
    """从 `tasks`（stage='roster-c1'）计算每个全局实体的 C1 `proper_name` 占比（完全确定性排序）。"""
    proper_cnt: dict[str, int] = collections.Counter()
    total_cnt: dict[str, int] = collections.Counter()

    rows = store.rows(
        "SELECT id, result FROM tasks WHERE run_id=? AND stage='roster-c1' AND status='completed' ORDER BY id",
        (run_id,),
    )
    for row in rows:
        raw_res = row.get("result")
        if not raw_res:
            continue
        try:
            payload = json.loads(raw_res) if isinstance(raw_res, str) else raw_res
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        for ent in payload.get("entities") or []:
            if not isinstance(ent, dict):
                continue
            mids = ent.get("mention_ids") or []
            eid_votes: collections.Counter[str] = collections.Counter()
            for mid in mids:
                geid = mention_to_eid.get(str(mid))
                if geid:
                    eid_votes[geid] += 1
            if not eid_votes:
                continue
            geid = min(eid_votes.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            stypes = ent.get("surface_types") or {}
            if isinstance(stypes, dict) and stypes:
                for surf in sorted(stypes):
                    stype = stypes[surf]
                    total_cnt[geid] += 1
                    if str(stype) == "proper_name":
                        proper_cnt[geid] += 1
            else:
                total_cnt[geid] += 1
                if not ent.get("only_non_proper"):
                    proper_cnt[geid] += 1

    ratios: dict[str, float | None] = {}
    for eid in sorted(total_cnt):
        tot = total_cnt[eid]
        ratios[eid] = round(proper_cnt[eid] / tot, 4) if tot > 0 else None
    return ratios, {eid: int(total_cnt[eid]) for eid in sorted(total_cnt)}


def extract_entity_scope_features(
    entity: dict[str, Any],
    *,
    facts: list[dict[str, Any]],
    c1_proper_ratio: float | None,
    mention_spans: list[tuple[int, int, str]],
    text: str,
    same_name_fragments: int,
    clean_names: list[str] | None = None,
) -> dict[str, Any]:
    """提取单个实体的确定性结构特征与最多 5 条全书均匀抽样原文语境。"""
    eid = str(entity.get("entity_id") or entity.get("id") or "")
    kind = str(entity.get("kind") or "")
    name = str(entity.get("name") or "").strip()

    holders: set[str] = set()
    for f in facts:
        if f.get("facet") == "holder":
            hv = str(f.get("value") or "").strip()
            if hv and hv not in ("未知", "无", "多人", "众人", "unknown", "none"):
                for part in re.split(r"[、,，/；;与和及]", hv):
                    p = part.strip()
                    if p and len(p) <= 20:
                        holders.add(p)

    sorted_spans = sorted(mention_spans, key=lambda x: (int(x[0]), int(x[1]), str(x[2])))
    n_mentions = len(sorted_spans)
    text_len = len(text)

    sample_contexts: list[str] = []
    if sorted_spans:
        if n_mentions <= 5:
            idxs = list(range(n_mentions))
        else:
            idxs = sorted({
                0,
                n_mentions // 4,
                n_mentions // 2,
                (3 * n_mentions) // 4,
                n_mentions - 1,
            })
        for idx in idxs:
            s, e, _ = sorted_spans[idx]
            lo = max(0, int(s) - 70)
            hi = min(text_len, int(e) + 70)
            snip = text[lo:hi].replace("\r", "").replace("\n", " ").strip()
            sample_contexts.append(snip)

    ordered_names = list(clean_names or ([name] if name else []))[:6]
    return {
        "id": eid,
        "kind": kind,
        "name": name,
        "clean_names": ordered_names,
        "c1_proper_ratio": round(float(c1_proper_ratio), 4) if c1_proper_ratio is not None else None,
        "distinct_holders": len(holders),
        "holder_samples": sorted(holders)[:6],
        "same_name_fragments": int(same_name_fragments),
        "mention_count": n_mentions,
        "sample_contexts": sample_contexts[:5],
    }


def build_entity_scope_tasks(
    describe_id: str,
    features_list: list[dict[str, Any]],
    *,
    batch_size: int = ENTITY_SCOPE_BATCH,
) -> list[dict[str, Any]]:
    """按实体 id 确定性排序并每批 20 实体打包 `describe-entity-scope` 任务。"""
    ordered = sorted(features_list, key=lambda item: str(item["id"]))
    tasks: list[dict[str, Any]] = []
    for batch_idx, offset in enumerate(range(0, len(ordered), batch_size)):
        chunk = ordered[offset : offset + batch_size]
        eids = [str(item["id"]) for item in chunk]
        task_id = "entity_scope-" + digest([
            "describe-entity-scope-v1",
            describe_id,
            batch_idx,
            eids,
            ENTITY_SCOPE_PROMPT_VERSION,
        ])
        tasks.append({
            "id": task_id,
            "stage": "describe-entity-scope",
            "entity_id": None,
            "start": offset,
            "end": offset + len(chunk),
            "entity_ids": eids,
            "entity_kinds": {str(item["id"]): str(item["kind"]) for item in chunk},
            "state": {
                "entities": [
                    {
                        "id": str(item["id"]),
                        "kind": str(item["kind"]),
                        "name": str(item["name"]),
                        "clean_names": list(item["clean_names"]),
                        "c1_proper_ratio": item["c1_proper_ratio"],
                        "distinct_holders": int(item["distinct_holders"]),
                        "holder_samples": list(item["holder_samples"]),
                        "same_name_fragments": int(item["same_name_fragments"]),
                        "mention_count": int(item["mention_count"]),
                        "sample_contexts": list(item["sample_contexts"])[:5],
                    }
                    for item in chunk
                ],
            },
        })
    return tasks
