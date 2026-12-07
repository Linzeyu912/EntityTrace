"""严格只读断点进度查询（不构造 Store、不建快照、不写任何表，支持与活跃写进程并发查询）。"""
from __future__ import annotations

import datetime
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from .discovery import plan_tasks

_ROSTER_STAGE_ORDER = (
    "roster-c1",
    "roster-c2-review",
    "roster-c2-propose",
    "roster-c2-verify",
    "roster-c3-link",
)
_NON_RESUMABLE_CATEGORIES = frozenset({"input", "config", "conflict", "local"})
_STOPPED_CATEGORIES = frozenset({"budget", "network", "quota"})


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    resolved = db_path.resolve()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"数据库文件不存在：{db_path}")
    wal_path = Path(str(resolved) + "-wal")
    uri = f"file:{resolved.as_posix()}?mode=ro"
    if not wal_path.exists():
        uri += "&immutable=1"
    con = sqlite3.connect(uri, uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    return con


def _table_exists(con: sqlite3.Connection, table_name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _safe_json_loads(raw: Any, default: Any = None) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def _parse_iso_utc(raw: Any) -> float | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.timestamp()


def _latest_timestamp(candidates: list[str | None]) -> tuple[str | None, int | None]:
    best_str: str | None = None
    best_ts: float | None = None
    for item in candidates:
        ts = _parse_iso_utc(item)
        if ts is None:
            continue
        if best_ts is None or ts > best_ts:
            best_ts = ts
            best_str = item
    if best_str is None or best_ts is None:
        return None, None
    now_ts = datetime.datetime.now(datetime.timezone.utc).timestamp()
    return best_str, max(0, int(round(now_ts - best_ts)))


def _valid_non_neg_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return int(value)
    return None


def _valid_non_neg_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        f = float(value)
        if math.isfinite(f) and f >= 0.0:
            return f
    return None


def _classify_describe_error_text(status: str, message: str) -> dict:
    from .pipeline import make_error_dict

    if status == "interrupted":
        return make_error_dict("interrupted", message)
    lower = message.lower()
    if any(k in message for k in ("余额或硬额度不足", "HTTP 402", "HTTP 429")) or "quota" in lower or "rate_limit" in lower:
        return make_error_dict("quota", message)
    if any(k in message for k in ("HTTP 401", "HTTP 403", "模型密钥", "凭证", "配置")):
        return make_error_dict("config", message)
    if any(k in message for k in ("预算", "request_budget", "time_budget")) or "budget" in lower:
        return make_error_dict("budget", message)
    if (
        any(k in message for k in ("网络失败", "断网", "超时", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "HTTP 529"))
        or "network" in lower
    ):
        return make_error_dict("network", message)
    if any(k in message for k in ("格式", "截断", "JSON", "模型输出")):
        return make_error_dict("model_output", message)
    if any(k in message for k in ("不存在", "须在", "不支持", "无效", "不能大于", "须为")):
        return make_error_dict("input", message)
    return make_error_dict("local", message)


def _resume_hint_for_error(category: str) -> str:
    if category == "config":
        return "配置或鉴权失败，请先检查 API 密钥与配置文件后再重试"
    if category == "input":
        return "输入或参数错误，请先修正输入文件、章节结构或命令行参数后再运行"
    if category == "conflict":
        return "结果版本冲突，请先重新查询最新 result_revision 后再提交"
    if category == "local":
        return "本地数据完整性或内部校验异常，请先核查数据库后再处理"
    if category == "quota":
        return "额度或限流暂停，请等待额度窗口恢复或充值后使用相同命令同库续跑（勿立即自动重试）"
    if category == "interrupted":
        return "已优雅中断并保留断点，可使用相同命令与参数同库续跑"
    return "存在可续跑断点，可使用相同命令与参数同库续跑"


def build_run_stages_from_conn(con: sqlite3.Connection, run_row: dict[str, Any]) -> list[dict[str, Any]]:
    """从只读连接构造 run 的 stages 列表；供 progress 子命令与 run 中断回执共用。"""
    run_id = str(run_row["id"])
    source_id = str(run_row["source_id"])
    config = _safe_json_loads(run_row["config"], {})
    if not isinstance(config, dict):
        config = {}
    state = _safe_json_loads(run_row["state"], {})
    if not isinstance(state, dict):
        state = {}

    ch_complete = bool((state.get("chapters") or {}).get("complete", False))
    disc_complete = bool((state.get("discovery") or {}).get("complete", False))
    id_complete = bool((state.get("identity") or {}).get("complete", False))

    stage_counts: dict[str, dict[str, int]] = {}
    if _table_exists(con, "tasks"):
        for row in con.execute(
            "SELECT stage, status, COUNT(*) AS cnt FROM tasks WHERE run_id=? GROUP BY stage, status",
            (run_id,),
        ).fetchall():
            stg = str(row["stage"])
            st = str(row["status"])
            cnt = int(row["cnt"])
            bucket = stage_counts.setdefault(stg, {"completed": 0, "failed": 0})
            if st == "completed":
                bucket["completed"] += cnt
            else:
                bucket["failed"] += cnt

    disc_completed = stage_counts.get("discovery", {}).get("completed", 0)
    disc_failed = stage_counts.get("discovery", {}).get("failed", 0)
    disc_total: int | None = None
    disc_remaining: int | None = None

    if _table_exists(con, "records") and _table_exists(con, "sources"):
        ch_rows = con.execute(
            "SELECT data FROM records WHERE run_id=? AND kind='chapter' ORDER BY start, id",
            (run_id,),
        ).fetchall()
        if ch_rows:
            src_row = con.execute(
                "SELECT id, text FROM sources WHERE id=?",
                (source_id,),
            ).fetchone()
            if src_row is not None:
                chapters = [_safe_json_loads(r["data"], {}) for r in ch_rows]
                chapters = [c for c in chapters if isinstance(c, dict) and "body_start" in c and "end" in c]
                if chapters:
                    task_chars = int(config.get("task_chars") or 9000)
                    planned = plan_tasks({"id": str(src_row["id"]), "text": str(src_row["text"])}, chapters, task_chars)
                    disc_total = len(planned)
                    disc_remaining = max(0, disc_total - disc_completed)

    other_stages = [s for s in stage_counts if s != "discovery"]
    ordered_other: list[str] = [s for s in _ROSTER_STAGE_ORDER if s in stage_counts]
    for s in sorted(other_stages):
        if s not in ordered_other:
            ordered_other.append(s)
    id_failed_total = sum(stage_counts[s]["failed"] for s in ordered_other)

    stages: list[dict[str, Any]] = [
        {
            "name": "chapters",
            "complete": ch_complete,
            "total": None,
            "completed": None,
            "failed": 0,
            "remaining": None,
        },
        {
            "name": "discovery",
            "complete": disc_complete,
            "total": disc_total,
            "completed": disc_completed,
            "failed": disc_failed,
            "remaining": disc_remaining,
        },
        {
            "name": "identity",
            "complete": id_complete,
            "total": None,
            "completed": None,
            "failed": id_failed_total,
            "remaining": None,
        },
    ]
    for stg in ordered_other:
        bucket = stage_counts[stg]
        stages.append({
            "name": stg,
            "complete": id_complete,
            "total": None,
            "completed": bucket["completed"],
            "failed": bucket["failed"],
            "remaining": None,
        })
    return stages


def build_describe_stages_from_conn(con: sqlite3.Connection, desc_row: dict[str, Any]) -> list[dict[str, Any]]:
    """从只读连接构造 describe 的 stages 列表；供 progress 子命令与 describe 中断回执共用。"""
    describe_id = str(desc_row["id"])
    config = _safe_json_loads(desc_row["config"], {})
    if not isinstance(config, dict):
        config = {}
    state = _safe_json_loads(desc_row["state"], {})
    if not isinstance(state, dict):
        state = {}

    desc_status = str(state.get("status") or "")
    prog = state.get("progress")
    if not isinstance(prog, dict):
        prog = {}

    counts: dict[str, dict[str, int]] = {
        "d1": {"completed": 0, "failed": 0},
        "verify": {"completed": 0, "failed": 0},
        "event_verify": {"completed": 0, "failed": 0},
        "persistence": {"completed": 0, "failed": 0},
        "entity_scope": {"completed": 0, "failed": 0},
        "attr_audit": {"completed": 0, "failed": 0},
    }
    if _table_exists(con, "describe_tasks"):
        for row in con.execute(
            "SELECT id, status, result FROM describe_tasks WHERE describe_id=?",
            (describe_id,),
        ).fetchall():
            tid = str(row["id"])
            status = str(row["status"])
            res_obj = _safe_json_loads(row["result"], {})
            if tid.startswith("persistence-"):
                bucket = "persistence"
            elif tid.startswith("entity_scope-"):
                bucket = "entity_scope"
            elif tid.startswith("attr_audit-"):
                bucket = "attr_audit"
            elif isinstance(res_obj, dict) and res_obj.get("stage") in ("describe-verify", "describe-verify-decision"):
                bucket = "verify"
            elif isinstance(res_obj, dict) and res_obj.get("stage") in ("describe-event-verify", "describe-event-verify-decision"):
                bucket = "event_verify"
            else:
                bucket = "d1"
            if status == "completed":
                counts[bucket]["completed"] += 1
            else:
                counts[bucket]["failed"] += 1

    verify_val = config.get("verify", state.get("verify", 0))
    verify_enabled = isinstance(verify_val, int) and not isinstance(verify_val, bool) and verify_val in (1, 3)
    persistence_enabled = bool(config.get("persistence"))
    entity_scope_enabled = bool(config.get("entity_scope") or config.get("entity_scope_prompt_version"))
    attr_audit_enabled = bool(config.get("attr_audit") or config.get("attr_audit_prompt_version"))

    stage_specs = [
        ("d1", True, "d1_total"),
        ("verify", verify_enabled, "verify_total"),
        ("event_verify", verify_enabled, "event_verify_total"),
        ("persistence", persistence_enabled, "persistence_total"),
        ("entity_scope", entity_scope_enabled, "entity_scope_total"),
        ("attr_audit", attr_audit_enabled, "attr_audit_total"),
    ]
    stages: list[dict[str, Any]] = []
    for name, enabled, total_key in stage_specs:
        comp = counts[name]["completed"]
        fail = counts[name]["failed"]
        if not enabled:
            stages.append({
                "name": name,
                "complete": True,
                "total": 0,
                "completed": comp,
                "failed": fail,
                "remaining": 0,
            })
            continue
        total = _valid_non_neg_int(prog.get(total_key))
        remaining = max(0, total - comp) if total is not None else None
        complete = (desc_status == "completed") or (total is not None and comp >= total and fail == 0)
        stages.append({
            "name": name,
            "complete": complete,
            "total": total,
            "completed": comp,
            "failed": fail,
            "remaining": remaining,
        })
    return stages


def query_run_stages(db_path: Path, run_id: str) -> list[dict[str, Any]]:
    con = _connect_readonly(db_path)
    try:
        row = con.execute(
            "SELECT id, source_id, config, state, created, updated FROM runs WHERE id=?",
            (run_id,),
        ).fetchone()
        if row is None:
            return []
        return build_run_stages_from_conn(con, dict(row))
    finally:
        con.close()


def query_describe_stages(db_path: Path, describe_id: str) -> list[dict[str, Any]]:
    con = _connect_readonly(db_path)
    try:
        if not _table_exists(con, "describe_runs"):
            return []
        row = con.execute(
            "SELECT id, run_id, config, state, created, updated FROM describe_runs WHERE id=?",
            (describe_id,),
        ).fetchone()
        if row is None:
            return []
        return build_describe_stages_from_conn(con, dict(row))
    finally:
        con.close()


def _query_run_progress(con: sqlite3.Connection, run_row: dict[str, Any]) -> dict[str, Any]:
    from .pipeline import PROTOCOL, infer_incomplete_stage_error, make_error_dict

    run_id = str(run_row["id"])
    state = _safe_json_loads(run_row["state"], {})
    if not isinstance(state, dict):
        state = {}

    stages = build_run_stages_from_conn(con, run_row)
    all_complete = all(bool((state.get(k) or {}).get("complete", False)) for k in ("chapters", "discovery", "identity"))

    # Blocking chapter review check
    has_blocking_chapter_issue = int((state.get("chapters") or {}).get("issues") or 0) > 0
    if not has_blocking_chapter_issue and _table_exists(con, "records"):
        for r in con.execute(
            "SELECT data FROM records WHERE run_id=? AND kind='review'",
            (run_id,),
        ).fetchall():
            item = _safe_json_loads(r["data"], {})
            if (
                isinstance(item, dict)
                and item.get("stage") == "chapters"
                and item.get("status", "pending") == "pending"
                and bool(item.get("blocking", False))
            ):
                has_blocking_chapter_issue = True
                break

    invocations: list[dict[str, Any]] = []
    if _table_exists(con, "records"):
        for r in con.execute(
            "SELECT data FROM records WHERE run_id=? AND kind='invocation' ORDER BY start, id",
            (run_id,),
        ).fetchall():
            obj = _safe_json_loads(r["data"], None)
            if isinstance(obj, dict):
                invocations.append(obj)
    closed_inv_ids = {str(inv.get("id")) for inv in invocations if inv.get("id")}

    describe_ids: set[str] = set()
    if _table_exists(con, "describe_runs"):
        describe_ids = {
            str(r["id"])
            for r in con.execute("SELECT id FROM describe_runs WHERE run_id=?", (run_id,)).fetchall()
        }

    open_invs: list[dict[str, Any]] = []
    call_timestamps: list[str | None] = []
    if _table_exists(con, "calls"):
        for r in con.execute(
            "SELECT invocation, MIN(created) AS first_c, MAX(created) AS last_c "
            "FROM calls WHERE run_id=? AND stage NOT LIKE 'describe-%' GROUP BY invocation",
            (run_id,),
        ).fetchall():
            inv_id = str(r["invocation"])
            if inv_id in describe_ids:
                continue
            call_timestamps.append(r["last_c"])
            if inv_id not in closed_inv_ids:
                open_invs.append({
                    "invocation": inv_id,
                    "first_c": r["first_c"],
                    "last_c": r["last_c"],
                })

    open_invocations = len(open_invs)
    closed_seconds = sum(float(inv.get("seconds") or 0.0) for inv in invocations)
    open_seconds = 0.0
    for oi in open_invs:
        t0 = _parse_iso_utc(oi["first_c"])
        t1 = _parse_iso_utc(oi["last_c"])
        if t0 is not None and t1 is not None and t1 >= t0:
            open_seconds += (t1 - t0)
    approximate = open_invocations > 0
    attempts = len(invocations) + open_invocations
    recorded_seconds = round(closed_seconds + open_seconds, 3)

    ts_candidates: list[str | None] = [run_row.get("updated"), run_row.get("created"), *call_timestamps]
    for inv in invocations:
        ts_candidates.append(inv.get("ended"))
        ts_candidates.append(inv.get("started"))
    last_activity_at, seconds_since = _latest_timestamp(ts_candidates)

    raw_err = state.get("last_error")
    if isinstance(raw_err, dict) and "category" in raw_err:
        last_error: dict | None = make_error_dict(str(raw_err["category"]), str(raw_err.get("message", "")))
    elif isinstance(raw_err, str) and raw_err:
        last_error = make_error_dict("local", raw_err)
    elif not all_complete and open_invocations == 0:
        last_error = infer_incomplete_stage_error(state)
    else:
        last_error = None

    has_any_progress = any(
        bool(s["complete"]) or (isinstance(s["completed"], int) and s["completed"] > 0) or s["failed"] > 0
        for s in stages
    )

    if open_invocations > 0:
        run_state_label = "running_or_killed"
    elif all_complete:
        run_state_label = "completed"
    elif last_error and last_error.get("category") == "interrupted":
        run_state_label = "interrupted"
    elif last_error and last_error.get("category") in _STOPPED_CATEGORIES:
        run_state_label = "stopped"
    elif last_error is not None or has_blocking_chapter_issue:
        run_state_label = "failed"
    elif attempts == 0 and not has_any_progress:
        run_state_label = "not_started"
    elif attempts == 0 and has_any_progress:
        run_state_label = "running_or_killed"
    else:
        run_state_label = "stopped"

    if run_state_label == "completed":
        resumable = False
        resume_hint = "运行已完成，无需续跑"
    elif has_blocking_chapter_issue:
        resumable = False
        resume_hint = "章节识别存在阻塞待审，请先运行 review --stage chapters 核查并修正输入后再处理"
    elif last_error and last_error.get("category") in _NON_RESUMABLE_CATEGORIES:
        resumable = False
        resume_hint = _resume_hint_for_error(str(last_error["category"]))
    elif run_state_label == "running_or_killed":
        resumable = True
        resume_hint = "进程可能仍在运行或已被强制终止；确认无活跃进程后可使用相同命令同库续跑"
    elif last_error is not None:
        resumable = True
        resume_hint = _resume_hint_for_error(str(last_error["category"]))
    else:
        resumable = True
        resume_hint = "存在可续跑断点，可使用相同命令与参数同库续跑"

    return {
        "protocol": PROTOCOL,
        "command": "progress",
        "target": "run",
        "run_id": run_id,
        "describe_id": None,
        "state": run_state_label,
        "resumable": resumable,
        "resume_hint": resume_hint,
        "last_error": last_error,
        "liveness": {
            "last_activity_at": last_activity_at,
            "seconds_since_last_activity": seconds_since,
            "open_invocations": open_invocations,
        },
        "elapsed": {
            "recorded_seconds": recorded_seconds,
            "attempts": attempts,
            "approximate": approximate,
        },
        "stages": stages,
        "error": None,
    }


def _query_describe_progress(con: sqlite3.Connection, desc_row: dict[str, Any]) -> dict[str, Any]:
    from .pipeline import PROTOCOL

    describe_id = str(desc_row["id"])
    run_id = str(desc_row["run_id"])
    state = _safe_json_loads(desc_row["state"], {})
    if not isinstance(state, dict):
        state = {}

    stages = build_describe_stages_from_conn(con, desc_row)
    desc_status = str(state.get("status") or "")

    first_call_c: str | None = None
    last_call_c: str | None = None
    if _table_exists(con, "calls"):
        crow = con.execute(
            "SELECT MIN(created) AS first_c, MAX(created) AS last_c FROM calls WHERE run_id=? AND invocation=?",
            (run_id, describe_id),
        ).fetchone()
        if crow is not None:
            first_call_c = crow["first_c"]
            last_call_c = crow["last_c"]

    ts_candidates: list[str | None] = [
        desc_row.get("updated"),
        state.get("heartbeat_at"),
        last_call_c,
        desc_row.get("created"),
    ]
    last_activity_at, seconds_since = _latest_timestamp(ts_candidates)
    open_invocations = 1 if desc_status == "running" else 0

    raw_err = state.get("error")
    last_error: dict | None = None
    if desc_status in ("interrupted", "failed") and raw_err:
        last_error = _classify_describe_error_text(desc_status, str(raw_err))
    elif desc_status == "interrupted":
        last_error = _classify_describe_error_text("interrupted", "收到中断信号，已停止派发新任务并保留断点")

    if desc_status == "completed":
        state_label = "completed"
    elif desc_status == "interrupted":
        state_label = "interrupted"
    elif desc_status == "running":
        state_label = "running_or_killed"
    elif desc_status == "failed":
        if last_error and last_error.get("category") in _STOPPED_CATEGORIES:
            state_label = "stopped"
        else:
            state_label = "failed"
    else:
        state_label = "not_started"

    raw_attempt = _valid_non_neg_int(state.get("attempt"))
    attempts = raw_attempt if raw_attempt is not None else (1 if desc_status in ("completed", "running", "interrupted", "failed") else 0)
    approximate = False
    if desc_status == "completed":
        stats = state.get("stats") if isinstance(state.get("stats"), dict) else {}
        wall = _valid_non_neg_float(stats.get("wall_seconds"))
        recorded_seconds = round(wall if wall is not None else 0.0, 3)
    else:
        accum = _valid_non_neg_float(state.get("wall_seconds_accum"))
        if accum is not None:
            recorded_seconds = round(accum, 3)
            approximate = desc_status == "running"
        else:
            t0 = _parse_iso_utc(first_call_c)
            t1 = _parse_iso_utc(last_call_c)
            if t0 is not None and t1 is not None and t1 >= t0:
                recorded_seconds = round(t1 - t0, 3)
            else:
                recorded_seconds = 0.0
            approximate = True

    if state_label == "completed":
        resumable = False
        resume_hint = "描述抽取已完成，无需续跑"
    elif last_error and last_error.get("category") in _NON_RESUMABLE_CATEGORIES:
        resumable = False
        resume_hint = _resume_hint_for_error(str(last_error["category"]))
    elif state_label == "running_or_killed":
        resumable = True
        resume_hint = "进程可能仍在运行或已被强制终止；确认无活跃进程后可使用相同命令同库续跑"
    elif last_error is not None:
        resumable = True
        resume_hint = _resume_hint_for_error(str(last_error["category"]))
    else:
        resumable = True
        resume_hint = "存在可续跑断点，可使用相同命令与参数同库续跑"

    return {
        "protocol": PROTOCOL,
        "command": "progress",
        "target": "describe",
        "run_id": run_id,
        "describe_id": describe_id,
        "state": state_label,
        "resumable": resumable,
        "resume_hint": resume_hint,
        "last_error": last_error,
        "liveness": {
            "last_activity_at": last_activity_at,
            "seconds_since_last_activity": seconds_since,
            "open_invocations": open_invocations,
        },
        "elapsed": {
            "recorded_seconds": recorded_seconds,
            "attempts": attempts,
            "approximate": approximate,
        },
        "stages": stages,
        "error": None,
    }


def query_progress(db_path: Path, target_id: str) -> dict[str, Any]:
    """严格只读查询 run_id 或 describe_id 的断点进度。"""
    tid = str(target_id or "").strip()
    if not tid:
        raise ValueError("必须提供非空运行或描述编号")
    con = _connect_readonly(db_path)
    try:
        if _table_exists(con, "runs"):
            run_row = con.execute(
                "SELECT id, source_id, config, state, created, updated FROM runs WHERE id=?",
                (tid,),
            ).fetchone()
            if run_row is not None:
                return _query_run_progress(con, dict(run_row))
        if _table_exists(con, "describe_runs"):
            desc_row = con.execute(
                "SELECT id, run_id, config, state, created, updated FROM describe_runs WHERE id=?",
                (tid,),
            ).fetchone()
            if desc_row is not None:
                return _query_describe_progress(con, dict(desc_row))
    finally:
        con.close()
    raise ValueError(f"运行或描述编号不存在：{tid}")
