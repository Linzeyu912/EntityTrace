from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from entitytrace.cli import _finish_main, main as cli_main
from entitytrace.config import Service
from entitytrace.describe import run_describe
from entitytrace.interrupt import (
    DEFAULT_GRACE_SECONDS,
    STOP_CONTROLLER,
    StopController,
    install_signal_handlers,
    validate_grace_seconds,
)
from entitytrace.models import BudgetError, ModelError, Models, RequestBudget, RunInterrupted, bounded_map
from entitytrace.pipeline import ALLOWED_ERROR_CATEGORIES, EXIT_CODE_BY_CATEGORY, RETRYABLE_CATEGORIES, classify_exception, run_pipeline
from entitytrace.progress import query_progress
from entitytrace.storage import Store
from entitytrace.util import digest, dumps, utc_now
from tests.test_chapters_veto_and_stats_023b import _StubDescribeModels, _build_minimal_roster_db
from tests.test_cli_contract import ContractFakeModels


def _invoke_cli(argv: list[str], *, models_cls=None) -> tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    clean_env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("DEEPSEEK_") and not k.startswith("TYPESAFE_")
    }
    patches = [
        patch.dict(os.environ, clean_env, clear=True),
        contextlib.redirect_stdout(out_buf),
        contextlib.redirect_stderr(err_buf),
    ]
    if models_cls is not None:
        patches.append(patch("entitytrace.pipeline.Models", models_cls))
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        rc = cli_main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


class InterruptAndProgressTests(unittest.TestCase):
    NOVEL_TEXT = (
        "第1章 渡口初雪\n"
        "沈墨在青石渡停船，阿墨与顾云隔岸相望，神秘旅人悄然登岸。\n"
        "第2章 客栈夜话\n"
        "沈墨回到青石渡客栈，顾云推门而入，沈墨递上热茶。\n"
        "第3章 风雨前夕\n"
        "沈墨与顾云在青石渡码头巡查，神秘旅人再度现身。\n"
    )

    def setUp(self):
        STOP_CONTROLLER.reset()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.input_path = self.root / "novel.txt"
        self.input_path.write_bytes(self.NOVEL_TEXT.encode("utf-8"))
        self.cfg_path = self.root / ".env"
        self.cfg_path.write_text("DEEPSEEK_API_KEY=test_key\n", encoding="utf-8")
        self.db_path = self.root / "run.sqlite3"
        self.out_root = self.root / "outputs"

    def tearDown(self):
        STOP_CONTROLLER.reset()
        self._tmp.cleanup()

    # --- 1. StopController & Signals ---

    def test_stop_controller_lifecycle_and_reset(self):
        ctrl = StopController()
        self.assertFalse(ctrl.stop_requested())
        self.assertIsNone(ctrl.grace_deadline())
        self.assertEqual(ctrl.abandoned_inflight(), 0)
        ctrl.set_active_inflight(3)
        self.assertEqual(ctrl.active_inflight(), 3)
        c1 = ctrl.request_stop("signal:2", grace_seconds=10.0)
        self.assertEqual(c1, 1)
        self.assertTrue(ctrl.stop_requested())
        self.assertEqual(ctrl.reason(), "signal:2")
        dl = ctrl.grace_deadline()
        self.assertIsNotNone(dl)
        self.assertGreater(dl, time.monotonic() + 5.0)
        c2 = ctrl.request_stop("signal:2")
        self.assertEqual(c2, 2)
        ctrl.add_abandoned_inflight(2)
        self.assertEqual(ctrl.abandoned_inflight(), 2)
        ctrl.reset(grace_seconds=5.0)
        self.assertFalse(ctrl.stop_requested())
        self.assertEqual(ctrl.grace_seconds(), 5.0)
        self.assertEqual(ctrl.abandoned_inflight(), 0)
        self.assertEqual(ctrl.signal_count(), 0)

    def test_grace_seconds_validation_bounds(self):
        self.assertEqual(validate_grace_seconds(0), 0.0)
        self.assertEqual(validate_grace_seconds(DEFAULT_GRACE_SECONDS), 20.0)
        self.assertEqual(validate_grace_seconds(120), 120.0)
        for bad in (-0.1, 120.1, True, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_grace_seconds(bad)  # type: ignore[arg-type]

    def test_signal_handler_first_and_second_signal_via_raise_signal(self):
        ctrl = StopController()
        ctrl.set_active_inflight(4)
        hard_codes: list[int] = []
        err_buf = io.StringIO()
        prev_sigint = signal.getsignal(signal.SIGINT)
        with install_signal_handlers(
            15.0,
            controller=ctrl,
            on_hard_exit=lambda code: hard_codes.append(code),
            stream=err_buf,
        ):
            ctrl.set_active_inflight(4)
            signal.raise_signal(signal.SIGINT)
            self.assertTrue(ctrl.stop_requested())
            self.assertEqual(hard_codes, [])
            self.assertIn("收到中断：停止派发新任务，等待 4 个在途请求收尾（最多 15 秒）", err_buf.getvalue())
            signal.raise_signal(signal.SIGINT)
            self.assertEqual(hard_codes, [130])
            self.assertIn("退出码 130", err_buf.getvalue())
        self.assertIs(signal.getsignal(signal.SIGINT), prev_sigint)

    # --- 2. bounded_map ---

    def test_bounded_map_normal_behavior_unchanged(self):
        active = 0
        peak = 0
        lock = threading.Lock()

        def worker(x: int) -> int:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.02)
            with lock:
                active -= 1
            return x * 2

        out = list(bounded_map(list(range(8)), worker, 3))
        self.assertEqual(sorted((k, v) for k, v, e in out if e is None), [(i, i * 2) for i in range(8)])
        self.assertLessEqual(peak, 3)
        self.assertEqual(STOP_CONTROLLER.active_inflight(), 0)

    def test_bounded_map_stops_dispatch_and_drains_inflight_within_grace(self):
        started: list[int] = []
        both_started = threading.Event()
        release = threading.Event()
        lock = threading.Lock()

        def worker(x: int) -> int:
            with lock:
                started.append(x)
                if len(started) >= 2:
                    both_started.set()
            release.wait(timeout=5.0)
            return x + 100

        def trigger_stop():
            both_started.wait(timeout=5.0)
            STOP_CONTROLLER.request_stop("test", grace_seconds=5.0)
            time.sleep(0.05)
            release.set()

        t = threading.Thread(target=trigger_stop, daemon=True)
        t.start()
        yielded: list[tuple[int, int]] = []
        with self.assertRaises(RunInterrupted) as cm:
            for item, val, err in bounded_map(list(range(6)), worker, 2):
                self.assertIsNone(err)
                yielded.append((item, val))
        t.join(timeout=2.0)
        self.assertEqual(sorted(started), [0, 1])
        self.assertEqual(sorted(yielded), [(0, 100), (1, 101)])
        self.assertEqual(cm.exception.abandoned_inflight, 0)
        self.assertEqual(STOP_CONTROLLER.abandoned_inflight(), 0)

    def test_bounded_map_abandons_slow_inflight_at_grace_deadline(self):
        both_started = threading.Event()
        never_release = threading.Event()
        lock = threading.Lock()
        started_cnt = 0

        def slow_worker(x: int) -> int:
            nonlocal started_cnt
            with lock:
                started_cnt += 1
                if started_cnt >= 2:
                    both_started.set()
            never_release.wait(timeout=10.0)
            return x

        def trigger_stop():
            both_started.wait(timeout=5.0)
            STOP_CONTROLLER.request_stop("test", grace_seconds=0.15)

        t = threading.Thread(target=trigger_stop, daemon=True)
        t.start()
        t0 = time.monotonic()
        try:
            with self.assertRaises(RunInterrupted) as cm:
                for _ in bounded_map(list(range(5)), slow_worker, 2):
                    pass
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 2.0)
            self.assertEqual(cm.exception.abandoned_inflight, 2)
            self.assertEqual(STOP_CONTROLLER.abandoned_inflight(), 2)
        finally:
            never_release.set()
            t.join(timeout=2.0)

    def test_bounded_map_suppresses_per_item_run_interrupted_from_caller(self):
        seen_errors: list[Exception] = []

        def worker(x: int) -> int:
            if x == 1:
                raise RunInterrupted("worker interrupted")
            return x

        with self.assertRaises(RunInterrupted):
            for _item, _val, err in bounded_map([0, 1, 2], worker, 1):
                if err is not None:
                    seen_errors.append(err)
        self.assertEqual(seen_errors, [])

    # --- 3. Models._request ---

    def test_models_request_blocks_new_http_when_stopped_and_writes_no_failed_call(self):
        store = Store(self.db_path)
        try:
            svc = {"discovery": Service("deepseek", "https://api.deepseek.com", "k", "deepseek-flash")}
            opener_calls = 0

            def fake_opener(*args, **kwargs):
                nonlocal opener_calls
                opener_calls += 1
                raise AssertionError("stopped 时不应发起 HTTP 请求")

            models = Models(store, "r1", "inv1", svc, opener=fake_opener, hedge_enabled=False)
            STOP_CONTROLLER.request_stop("test")
            with self.assertRaises(RunInterrupted):
                models._request("discovery", "/chat/completions", {"k": 1}, "discovery", lambda r: None)
            self.assertEqual(opener_calls, 0)
            self.assertEqual(store.rows("SELECT * FROM calls WHERE run_id='r1'"), [])
        finally:
            store.close()

    def test_models_request_cache_hit_unaffected_when_stopped(self):
        store = Store(self.db_path)
        try:
            svc = {"discovery": Service("deepseek", "https://api.deepseek.com", "k", "deepseek-flash")}
            payload = {"k": "cached"}
            req_id = digest(["http-v1", svc["discovery"].public(), "/chat/completions", payload])
            cached_resp = {"ok": True}
            store.execute(
                "INSERT INTO request_cache VALUES(?,?,?,?,?,?)",
                (req_id, "discovery", "deepseek-flash", dumps(payload), dumps(cached_resp), utc_now()),
            )
            models = Models(store, "r1", "inv1", svc, hedge_enabled=False)
            STOP_CONTROLLER.request_stop("test")
            raw, rid = models._request("discovery", "/chat/completions", payload, "discovery", lambda r: None)
            self.assertEqual(raw, cached_resp)
            self.assertEqual(rid, req_id)
        finally:
            store.close()

    def test_models_request_interrupts_during_cooldown_sleep(self):
        store = Store(self.db_path)
        try:
            svc = {"discovery": Service("deepseek", "https://api.deepseek.com", "k", "deepseek-flash")}
            models = Models(store, "r1", "inv1", svc, hedge_enabled=False)
            models.cooldown["discovery"] = time.monotonic() + 30.0

            def stop_soon():
                time.sleep(0.1)
                STOP_CONTROLLER.request_stop("test")

            t = threading.Thread(target=stop_soon, daemon=True)
            t.start()
            t0 = time.monotonic()
            with self.assertRaises(RunInterrupted):
                models._request("discovery", "/chat/completions", {"k": 2}, "discovery", lambda r: None)
            t.join(timeout=2.0)
            self.assertLess(time.monotonic() - t0, 1.5)
        finally:
            store.close()

    # --- 4. Stages create 0 failed tasks on interrupt ---

    def test_discovery_interrupt_creates_zero_failed_tasks_and_resumes_cleanly(self):
        class InterruptSecondDiscovery(ContractFakeModels):
            disc_done = 0

            def generate(self, system, state, stage, validate, *args, **kwargs):
                if stage == "discovery":
                    if InterruptSecondDiscovery.disc_done >= 1:
                        STOP_CONTROLLER.request_stop("test", grace_seconds=2.0)
                        raise RunInterrupted("discovery interrupted")
                    res = super().generate(system, state, stage, validate, *args, **kwargs)
                    InterruptSecondDiscovery.disc_done += 1
                    return res
                return super().generate(system, state, stage, validate, *args, **kwargs)

        rc1, out1, _ = _invoke_cli([
            "run", str(self.input_path), "--db", str(self.db_path),
            "--output", str(self.out_root), "--config", str(self.cfg_path),
            "--discovery-concurrency", "1", "--json",
        ], models_cls=InterruptSecondDiscovery)
        self.assertEqual(rc1, 2)
        doc1 = json.loads(out1.strip())
        self.assertEqual(doc1["error"]["category"], "interrupted")
        self.assertTrue(doc1["error"]["retryable"])
        self.assertIn("resume", doc1)
        self.assertTrue(doc1["resume"]["resumable"])
        self.assertIn(f"entitytrace progress {doc1['run_id']}", doc1["resume"]["progress_command"])

        # Assert 0 failed discovery tasks in DB
        store = Store(self.db_path)
        try:
            failed = store.rows("SELECT * FROM tasks WHERE run_id=? AND status='failed'", (doc1["run_id"],))
            completed = store.rows("SELECT * FROM tasks WHERE run_id=? AND stage='discovery' AND status='completed'", (doc1["run_id"],))
            self.assertEqual(len(failed), 0)
            self.assertEqual(len(completed), 1)
        finally:
            store.close()

        # Check progress matches receipt resume.stages
        prog = query_progress(self.db_path, doc1["run_id"])
        self.assertEqual(prog["state"], "interrupted")
        self.assertTrue(prog["resumable"])
        self.assertEqual(prog["stages"], doc1["resume"]["stages"])
        disc_stage = next(s for s in prog["stages"] if s["name"] == "discovery")
        self.assertEqual(disc_stage["total"], 3)
        self.assertEqual(disc_stage["completed"], 1)
        self.assertEqual(disc_stage["remaining"], 2)
        self.assertEqual(disc_stage["failed"], 0)

        # Resume completes cleanly
        rc2, out2, _ = _invoke_cli([
            "run", str(self.input_path), "--db", str(self.db_path),
            "--output", str(self.out_root), "--config", str(self.cfg_path),
            "--discovery-concurrency", "1", "--json",
        ], models_cls=ContractFakeModels)
        self.assertEqual(rc2, 0)
        doc2 = json.loads(out2.strip())
        self.assertIsNone(doc2["error"])
        self.assertNotIn("resume", doc2)

    def test_roster_interrupt_creates_zero_failed_tasks_and_resumes_cleanly(self):
        class InterruptOnC1(ContractFakeModels):
            c1_done = 0

            def generate(self, system, state, stage, validate, *args, **kwargs):
                if stage == "roster-c1":
                    if InterruptOnC1.c1_done >= 1:
                        STOP_CONTROLLER.request_stop("test", grace_seconds=2.0)
                        raise RunInterrupted("roster interrupted")
                    res = super().generate(system, state, stage, validate, *args, **kwargs)
                    InterruptOnC1.c1_done += 1
                    return res
                return super().generate(system, state, stage, validate, *args, **kwargs)

        rc1, out1, _ = _invoke_cli([
            "run", str(self.input_path), "--db", str(self.db_path),
            "--output", str(self.out_root), "--config", str(self.cfg_path),
            "--discovery-concurrency", "1", "--json",
        ], models_cls=InterruptOnC1)
        self.assertEqual(rc1, 2)
        doc1 = json.loads(out1.strip())
        self.assertEqual(doc1["error"]["category"], "interrupted")

        store = Store(self.db_path)
        try:
            failed = store.rows("SELECT * FROM tasks WHERE run_id=? AND status='failed'", (doc1["run_id"],))
            c1_done = store.rows("SELECT * FROM tasks WHERE run_id=? AND stage='roster-c1' AND status='completed'", (doc1["run_id"],))
            self.assertEqual(len(failed), 0)
            self.assertEqual(len(c1_done), 1)
        finally:
            store.close()

        prog = query_progress(self.db_path, doc1["run_id"])
        self.assertEqual(prog["state"], "interrupted")
        c1_stage = next(s for s in prog["stages"] if s["name"] == "roster-c1")
        self.assertEqual(c1_stage["completed"], 1)
        self.assertEqual(c1_stage["failed"], 0)
        self.assertIsNone(c1_stage["total"])
        self.assertIsNone(c1_stage["remaining"])

        rc2, out2, _ = _invoke_cli([
            "run", str(self.input_path), "--db", str(self.db_path),
            "--output", str(self.out_root), "--config", str(self.cfg_path),
            "--discovery-concurrency", "1", "--json",
        ], models_cls=ContractFakeModels)
        self.assertEqual(rc2, 0)
        self.assertNotIn("resume", json.loads(out2.strip()))

    def test_describe_interrupt_creates_zero_failed_tasks_and_cli_envelope_and_exit_2(self):
        desc_db = self.root / "desc_intr.sqlite3"
        store, run_id = _build_minimal_roster_db(desc_db)
        store.close()

        class InterruptOnSecondD1(_StubDescribeModels):
            def __init__(self, store_arg, run_id_arg, invocation_arg, services_arg, *args, **kwargs):
                super().__init__(store_arg, run_id_arg, services_arg)

            def generate(self, system, state, stage, validate, max_tokens=8000, temperature=None):
                if stage == "describe-d1" and self.calls >= 1:
                    STOP_CONTROLLER.request_stop("test", grace_seconds=2.0)
                    raise RunInterrupted("describe interrupted")
                return super().generate(system, state, stage, validate, max_tokens=max_tokens, temperature=temperature)

        out_buf, err_buf = io.StringIO(), io.StringIO()
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith(("DEEPSEEK_", "TYPESAFE_"))}
        with patch.dict(os.environ, clean_env, clear=True), \
             patch("entitytrace.describe.Models", InterruptOnSecondD1), \
             contextlib.redirect_stdout(out_buf), \
             contextlib.redirect_stderr(err_buf):
            rc = cli_main([
                "describe", run_id,
                "--db", str(desc_db),
                "--config", str(self.cfg_path),
                "--top-k", "5", "--kinds", "person",
                "--views", "1", "--verify", "1", "--persistence", "1",
                "--concurrency", "1", "--decision", "off",
                "--out", str(self.root / "desc_out.json"),
            ])
        self.assertEqual(rc, 2)
        env_doc = json.loads(out_buf.getvalue().strip())
        self.assertEqual(
            set(env_doc.keys()),
            {"protocol", "command", "run_id", "describe_id", "error", "resume"},
        )
        self.assertEqual(env_doc["protocol"], "entitytrace.v1")
        self.assertEqual(env_doc["command"], "describe")
        self.assertEqual(env_doc["run_id"], run_id)
        self.assertTrue(env_doc["describe_id"])
        self.assertEqual(env_doc["error"]["category"], "interrupted")
        self.assertTrue(env_doc["error"]["retryable"])
        self.assertTrue(env_doc["resume"]["resumable"])

        # Assert 0 failed describe_tasks and status == 'interrupted'
        st = Store(desc_db)
        try:
            failed = st.rows("SELECT * FROM describe_tasks WHERE describe_id=? AND status!='completed'", (env_doc["describe_id"],))
            done = st.rows("SELECT * FROM describe_tasks WHERE describe_id=? AND status='completed'", (env_doc["describe_id"],))
            dr = json.loads(st.rows("SELECT state FROM describe_runs WHERE id=?", (env_doc["describe_id"],))[0]["state"])
            self.assertEqual(len(failed), 0)
            self.assertEqual(len(done), 1)
            self.assertEqual(dr["status"], "interrupted")
            self.assertEqual(dr["progress"]["d1_total"], 2)
        finally:
            st.close()

        prog = query_progress(desc_db, env_doc["describe_id"])
        self.assertEqual(prog["target"], "describe")
        self.assertEqual(prog["state"], "interrupted")
        self.assertEqual(prog["stages"], env_doc["resume"]["stages"])
        d1_stage = next(s for s in prog["stages"] if s["name"] == "d1")
        self.assertEqual(d1_stage["total"], 2)
        self.assertEqual(d1_stage["completed"], 1)
        self.assertEqual(d1_stage["remaining"], 1)

    # --- 5. Error category / non-interrupt invariance / hard exit ---

    def test_error_category_constants_and_classify_priority(self):
        self.assertIn("interrupted", ALLOWED_ERROR_CATEGORIES)
        self.assertIn("interrupted", RETRYABLE_CATEGORIES)
        self.assertEqual(EXIT_CODE_BY_CATEGORY["interrupted"], 2)
        err = classify_exception(RunInterrupted("停机"))
        self.assertEqual(err, {"category": "interrupted", "message": "停机", "retryable": True})

    def test_cli_grace_seconds_invalid_rejected_with_input_exit_1(self):
        rc1, out1, _ = _invoke_cli([
            "run", str(self.input_path), "--db", str(self.db_path),
            "--config", str(self.cfg_path), "--grace-seconds", "121", "--json",
        ])
        self.assertEqual(rc1, 1)
        self.assertEqual(json.loads(out1.strip())["error"]["category"], "input")

        store, run_id = _build_minimal_roster_db(self.root / "g.sqlite3")
        store.close()
        rc2, out2, _ = _invoke_cli([
            "describe", run_id, "--db", str(self.root / "g.sqlite3"),
            "--config", str(self.cfg_path), "--grace-seconds", "-1",
        ])
        self.assertEqual(rc2, 1)
        self.assertEqual(json.loads(out2.strip())["error"]["category"], "input")

    def test_cli_finish_main_hard_exit_contract(self):
        STOP_CONTROLLER.reset()
        STOP_CONTROLLER.add_abandoned_inflight(2)
        with patch("entitytrace.cli.os._exit") as mock_exit:
            self.assertEqual(_finish_main(2, is_process_entry=False), 2)
            mock_exit.assert_not_called()
            _finish_main(2, is_process_entry=True)
            mock_exit.assert_called_once_with(2)
        STOP_CONTROLLER.reset()
        with patch("entitytrace.cli.os._exit") as mock_exit:
            self.assertEqual(_finish_main(2, is_process_entry=True), 2)
            mock_exit.assert_not_called()

    # --- 6. Describe cumulative wall clock (5 scenarios) ---

    def test_describe_cumulative_wall_after_graceful_interrupt(self):
        store, run_id = _build_minimal_roster_db(self.root / "cw1.sqlite3")
        try:
            svc = {"discovery": Service("deepseek", "https://api.deepseek.com", "k", "deepseek-flash")}

            class InterruptFirst(_StubDescribeModels):
                def generate(self, system, state, stage, validate, max_tokens=8000, temperature=None):
                    if stage == "describe-d1" and self.calls >= 1:
                        STOP_CONTROLLER.request_stop("test")
                        raise RunInterrupted("stop1")
                    return super().generate(system, state, stage, validate, max_tokens=max_tokens, temperature=temperature)

            perf_vals = iter([100.0, 100.0, 100.5, 112.5, 112.5])
            with patch("entitytrace.describe.time.perf_counter", side_effect=lambda: next(perf_vals)):
                with self.assertRaises(RunInterrupted):
                    run_describe(
                        store, run_id, services=svc, models=InterruptFirst(store, run_id, svc),
                        top_k=5, kinds=["person"], views=1, verify=0, persistence=0, concurrency=1,
                    )
            STOP_CONTROLLER.reset()
            dr_mid = json.loads(store.rows("SELECT state FROM describe_runs")[0]["state"])
            self.assertEqual(dr_mid["status"], "interrupted")
            self.assertEqual(dr_mid["attempt"], 1)
            self.assertAlmostEqual(dr_mid["wall_seconds_accum"], 12.5, places=3)

            mono_vals = iter([200.0, 207.25])
            with patch("entitytrace.describe.time.monotonic", side_effect=lambda: next(mono_vals)):
                r2 = run_describe(
                    store, run_id, services=svc, models=_StubDescribeModels(store, run_id, svc),
                    top_k=5, kinds=["person"], views=1, verify=0, persistence=0, concurrency=1,
                )
            self.assertAlmostEqual(r2["document"]["stats"]["wall_seconds"], 19.75, places=3)
        finally:
            store.close()

    def test_describe_cumulative_wall_after_failure(self):
        store, run_id = _build_minimal_roster_db(self.root / "cw2.sqlite3")
        try:
            svc = {"discovery": Service("deepseek", "https://api.deepseek.com", "k", "deepseek-flash")}

            class FailSecond(_StubDescribeModels):
                def generate(self, system, state, stage, validate, max_tokens=8000, temperature=None):
                    if stage == "describe-d1" and self.calls >= 1:
                        raise BudgetError("预算耗尽", category="budget", stop_reason="request_budget")
                    return super().generate(system, state, stage, validate, max_tokens=max_tokens, temperature=temperature)

            perf_vals = iter([50.0, 50.0, 50.2, 58.0, 58.0])
            with patch("entitytrace.describe.time.perf_counter", side_effect=lambda: next(perf_vals)):
                with self.assertRaises(BudgetError):
                    run_describe(
                        store, run_id, services=svc, models=FailSecond(store, run_id, svc),
                        top_k=5, kinds=["person"], views=1, verify=0, persistence=0, concurrency=1,
                    )
            dr_mid = json.loads(store.rows("SELECT state FROM describe_runs")[0]["state"])
            self.assertEqual(dr_mid["status"], "failed")
            self.assertAlmostEqual(dr_mid["wall_seconds_accum"], 8.0, places=3)

            mono_vals = iter([10.0, 14.5])
            with patch("entitytrace.describe.time.monotonic", side_effect=lambda: next(mono_vals)):
                r2 = run_describe(
                    store, run_id, services=svc, models=_StubDescribeModels(store, run_id, svc),
                    top_k=5, kinds=["person"], views=1, verify=0, persistence=0, concurrency=1,
                )
            self.assertAlmostEqual(r2["document"]["stats"]["wall_seconds"], 12.5, places=3)
        finally:
            store.close()

    def test_describe_cumulative_wall_after_hard_kill_running_heartbeat(self):
        store, run_id = _build_minimal_roster_db(self.root / "cw3.sqlite3")
        try:
            svc = {"discovery": Service("deepseek", "https://api.deepseek.com", "k", "deepseek-flash")}
            r_init = run_describe(
                store, run_id, services=svc, models=_StubDescribeModels(store, run_id, svc),
                top_k=5, kinds=["person"], views=1, verify=0, persistence=0, concurrency=1,
            )
            did = r_init["describe_id"]
            # Simulate hard kill while status == "running" with persisted heartbeat wall_seconds_accum
            killed_state = {
                "status": "running",
                "views": 1,
                "verify": 0,
                "attempt": 1,
                "wall_seconds_prior": 0.0,
                "wall_seconds_accum": 42.5,
                "heartbeat_at": utc_now(),
                "progress": {"d1_total": 2, "verify_total": 0, "event_verify_total": 0, "persistence_total": 0},
            }
            store.execute("UPDATE describe_runs SET state=? WHERE id=?", (dumps(killed_state), did))
            # Delete 1 task so resume actually runs
            tid = store.rows("SELECT id FROM describe_tasks WHERE describe_id=? LIMIT 1", (did,))[0]["id"]
            store.execute("DELETE FROM describe_tasks WHERE describe_id=? AND id=?", (did, tid))

            mono_vals = iter([300.0, 305.5])
            with patch("entitytrace.describe.time.monotonic", side_effect=lambda: next(mono_vals)):
                r_resumed = run_describe(
                    store, run_id, services=svc, models=_StubDescribeModels(store, run_id, svc),
                    top_k=5, kinds=["person"], views=1, verify=0, persistence=0, concurrency=1,
                )
            self.assertAlmostEqual(r_resumed["document"]["stats"]["wall_seconds"], 48.0, places=3)
        finally:
            store.close()

    def test_describe_cumulative_wall_legacy_db_without_accum_and_pure_cache_replay(self):
        store, run_id = _build_minimal_roster_db(self.root / "cw4.sqlite3")
        try:
            svc = {"discovery": Service("deepseek", "https://api.deepseek.com", "k", "deepseek-flash")}
            r0 = run_describe(
                store, run_id, services=svc, models=_StubDescribeModels(store, run_id, svc),
                top_k=5, kinds=["person"], views=1, verify=0, persistence=0, concurrency=1,
            )
            did = r0["describe_id"]
            # Legacy interrupted/failed state lacking wall_seconds_accum
            store.execute(
                "UPDATE describe_runs SET state=? WHERE id=?",
                (dumps({"status": "failed", "views": 1, "verify": 0, "error": "old crash"}), did),
            )
            mono_vals = iter([10.0, 26.25])
            with patch("entitytrace.describe.time.monotonic", side_effect=lambda: next(mono_vals)):
                r1 = run_describe(
                    store, run_id, services=svc, models=_StubDescribeModels(store, run_id, svc),
                    top_k=5, kinds=["person"], views=1, verify=0, persistence=0, concurrency=1,
                )
            self.assertAlmostEqual(r1["document"]["stats"]["wall_seconds"], 16.25, places=3)
            # Completed state preserves exact 6 legacy keys
            comp_state = json.loads(store.rows("SELECT state FROM describe_runs WHERE id=?", (did,))[0]["state"])
            self.assertEqual(
                set(comp_state.keys()),
                {"status", "views", "verify", "stats", "result_revision", "active_correction_ids"},
            )
            # Pure cache replay preserves completed wall_seconds
            mono_vals2 = iter([100.0, 100.05])
            with patch("entitytrace.describe.time.monotonic", side_effect=lambda: next(mono_vals2)):
                r2 = run_describe(
                    store, run_id, services=svc, models=_StubDescribeModels(store, run_id, svc),
                    top_k=5, kinds=["person"], views=1, verify=0, persistence=0, concurrency=1,
                )
            self.assertAlmostEqual(r2["document"]["stats"]["wall_seconds"], 16.25, places=3)
        finally:
            store.close()

    def test_describe_heartbeat_writes_all_stage_totals(self):
        store, run_id = _build_minimal_roster_db(self.root / "hb.sqlite3")
        try:
            svc = {"discovery": Service("deepseek", "https://api.deepseek.com", "k", "deepseek-flash")}
            captured_states: list[dict] = []
            orig_execute = store.execute

            def spy_execute(sql, args=()):
                if "UPDATE describe_runs SET state=?" in sql and args:
                    captured_states.append(json.loads(args[0]))
                return orig_execute(sql, args)

            with patch.object(store, "execute", side_effect=spy_execute):
                run_describe(
                    store, run_id, services=svc, models=_StubDescribeModels(store, run_id, svc),
                    top_k=5, kinds=["person"], views=1, verify=1, persistence=1, concurrency=1,
                )
            running_states = [s for s in captured_states if s.get("status") == "running"]
            self.assertGreaterEqual(len(running_states), 4)
            last_running = running_states[-1]
            self.assertEqual(last_running["progress"]["d1_total"], 2)
            self.assertGreaterEqual(last_running["progress"]["verify_total"], 1)
            self.assertEqual(last_running["progress"]["event_verify_total"], 0)
            self.assertEqual(last_running["progress"]["persistence_total"], 1)
            self.assertIn("heartbeat_at", last_running)
        finally:
            store.close()

    # --- 7. progress subcommand ---

    def test_progress_run_states_open_invocations_and_blocking_chapters(self):
        rc, out, _ = _invoke_cli([
            "run", str(self.input_path), "--db", str(self.db_path),
            "--output", str(self.out_root), "--config", str(self.cfg_path),
            "--json",
        ], models_cls=ContractFakeModels)
        self.assertEqual(rc, 0)
        run_id = json.loads(out.strip())["run_id"]

        # 1) completed
        p_comp = query_progress(self.db_path, run_id)
        self.assertEqual(p_comp["target"], "run")
        self.assertEqual(p_comp["state"], "completed")
        self.assertFalse(p_comp["resumable"])
        self.assertIsNone(p_comp["describe_id"])
        self.assertIsNone(p_comp["error"])
        self.assertEqual(p_comp["liveness"]["open_invocations"], 0)
        self.assertFalse(p_comp["elapsed"]["approximate"])

        # 2) describe calls must NOT count as open_invocations for run
        st = Store(self.db_path)
        try:
            st.call(run_id, "fake-desc-id", "describe-d1", "req-d1", "discovery", 1, "success", 1.2, {})
        finally:
            st.close()
        p_after_desc_call = query_progress(self.db_path, run_id)
        self.assertEqual(p_after_desc_call["liveness"]["open_invocations"], 0)
        self.assertEqual(p_after_desc_call["state"], "completed")

        # 3) open invocation -> running_or_killed, approximate=True, resumable=True
        st = Store(self.db_path)
        try:
            st.execute(
                "INSERT INTO calls(run_id,invocation,stage,request_id,service,attempt,status,seconds,detail,created) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (run_id, "open-inv-1", "discovery", "req-o1", "discovery", 1, "success", 1.0, "{}", "2026-12-06T10:00:00Z"),
            )
            st.execute(
                "INSERT INTO calls(run_id,invocation,stage,request_id,service,attempt,status,seconds,detail,created) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (run_id, "open-inv-1", "discovery", "req-o2", "discovery", 1, "success", 1.0, "{}", "2026-12-06T10:00:25Z"),
            )
        finally:
            st.close()
        p_open = query_progress(self.db_path, run_id)
        self.assertEqual(p_open["state"], "running_or_killed")
        self.assertTrue(p_open["resumable"])
        self.assertEqual(p_open["liveness"]["open_invocations"], 1)
        self.assertTrue(p_open["elapsed"]["approximate"])
        self.assertGreaterEqual(p_open["elapsed"]["recorded_seconds"], 25.0)

        # 4) blocking chapter issue -> resumable=False
        st = Store(self.db_path)
        try:
            st.execute("DELETE FROM calls WHERE invocation='open-inv-1'")
            st.state(run_id, chapters={"complete": False, "issues": 1}, discovery={"complete": False}, identity={"complete": False}, last_error=None)
        finally:
            st.close()
        p_blk = query_progress(self.db_path, run_id)
        self.assertEqual(p_blk["state"], "failed")
        self.assertFalse(p_blk["resumable"])
        self.assertIn("chapters", p_blk["resume_hint"])

    def test_progress_run_not_started_and_non_resumable_config_error(self):
        st = Store(self.db_path)
        try:
            now = utc_now()
            st.execute("INSERT INTO sources VALUES(?,?,?,?)", ("s1", dumps({"id": "s1"}), "第1章 甲\n正文。", b"x"))
            st.execute("INSERT INTO runs VALUES(?,?,?,?,?,?)", ("r-new", "s1", dumps({"task_chars": 9000}), "{}", now, now))
            st.execute(
                "INSERT INTO runs VALUES(?,?,?,?,?,?)",
                ("r-cfg", "s1", dumps({"task_chars": 9000}), dumps({"last_error": {"category": "config", "message": "缺少密钥"}}), now, now),
            )
        finally:
            st.close()

        p_new = query_progress(self.db_path, "r-new")
        self.assertEqual(p_new["state"], "not_started")
        self.assertTrue(p_new["resumable"])

        p_cfg = query_progress(self.db_path, "r-cfg")
        self.assertEqual(p_cfg["state"], "failed")
        self.assertFalse(p_cfg["resumable"])
        self.assertEqual(p_cfg["last_error"]["category"], "config")
        self.assertIn("密钥", p_cfg["resume_hint"])

    def test_progress_describe_legacy_db_null_totals_and_states(self):
        store, run_id = _build_minimal_roster_db(self.root / "prog_d.sqlite3")
        try:
            svc = {"discovery": Service("deepseek", "https://api.deepseek.com", "k", "deepseek-flash")}
            r = run_describe(
                store, run_id, services=svc, models=_StubDescribeModels(store, run_id, svc),
                top_k=5, kinds=["person"], views=1, verify=1, persistence=1, concurrency=1,
            )
            did = r["describe_id"]
            # Legacy running state without progress or wall_seconds_accum
            store.execute(
                "UPDATE describe_runs SET state=? WHERE id=?",
                (dumps({"status": "running", "views": 1, "verify": 1}), did),
            )
            store.execute(
                "INSERT INTO calls(run_id,invocation,stage,request_id,service,attempt,status,seconds,detail,created) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (run_id, did, "describe-d1", "c1", "discovery", 1, "success", 2.0, "{}", "2026-12-06T10:00:00Z"),
            )
            store.execute(
                "INSERT INTO calls(run_id,invocation,stage,request_id,service,attempt,status,seconds,detail,created) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (run_id, did, "describe-d1", "c2", "discovery", 1, "success", 2.0, "{}", "2026-12-06T10:00:15Z"),
            )
        finally:
            store.close()

        p_leg = query_progress(self.root / "prog_d.sqlite3", did)
        self.assertEqual(p_leg["target"], "describe")
        self.assertEqual(p_leg["state"], "running_or_killed")
        self.assertTrue(p_leg["resumable"])
        self.assertTrue(p_leg["elapsed"]["approximate"])
        self.assertAlmostEqual(p_leg["elapsed"]["recorded_seconds"], 15.0, places=3)
        by_name = {s["name"]: s for s in p_leg["stages"]}
        self.assertIsNone(by_name["d1"]["total"])
        self.assertIsNone(by_name["d1"]["remaining"])
        self.assertEqual(by_name["d1"]["completed"], 2)
        self.assertEqual(by_name["verify"]["completed"], 1)
        self.assertEqual(by_name["persistence"]["completed"], 1)

    def test_progress_cli_readonly_db_bytes_unchanged_and_unknown_id_exit_1(self):
        rc, out, _ = _invoke_cli([
            "run", str(self.input_path), "--db", str(self.db_path),
            "--output", str(self.out_root), "--config", str(self.cfg_path),
            "--json",
        ], models_cls=ContractFakeModels)
        self.assertEqual(rc, 0)
        run_id = json.loads(out.strip())["run_id"]

        wal_path = Path(str(self.db_path) + "-wal")
        before_db = self.db_path.read_bytes()
        before_wal = wal_path.read_bytes() if wal_path.exists() else None

        rc_p, out_p, _ = _invoke_cli(["progress", run_id, "--db", str(self.db_path)])
        self.assertEqual(rc_p, 0)
        doc_p = json.loads(out_p.strip())
        self.assertEqual(doc_p["protocol"], "entitytrace.v1")
        self.assertEqual(doc_p["command"], "progress")
        self.assertEqual(doc_p["run_id"], run_id)

        after_db = self.db_path.read_bytes()
        after_wal = wal_path.read_bytes() if wal_path.exists() else None
        self.assertEqual(before_db, after_db)
        self.assertEqual(before_wal, after_wal)

        # Unknown ID -> input error, exit 1
        rc_u, out_u, _ = _invoke_cli(["progress", "nonexistent-id-xyz", "--db", str(self.db_path)])
        self.assertEqual(rc_u, 1)
        doc_u = json.loads(out_u.strip())
        self.assertEqual(doc_u["protocol"], "entitytrace.v1")
        self.assertEqual(doc_u["command"], "progress")
        self.assertEqual(doc_u["error"]["category"], "input")
        self.assertFalse(doc_u["error"]["retryable"])

        # Missing DB -> input error, exit 1
        rc_m, out_m, _ = _invoke_cli(["progress", run_id, "--db", str(self.root / "missing.sqlite3")])
        self.assertEqual(rc_m, 1)
        self.assertEqual(json.loads(out_m.strip())["error"]["category"], "input")

    def test_progress_concurrent_read_while_wal_writer_open_leaves_bytes_unchanged(self):
        st = Store(self.db_path)
        try:
            now = utc_now()
            st.execute("INSERT INTO sources VALUES(?,?,?,?)", ("s1", dumps({"id": "s1"}), "第1章 甲\n正文。", b"x"))
            st.execute("INSERT INTO runs VALUES(?,?,?,?,?,?)", ("r-live", "s1", dumps({"task_chars": 9000}), "{}", now, now))
            st.execute(
                "INSERT INTO tasks VALUES(?,?,?,?,?,?,?,?)",
                ("r-live", "t1", "discovery", 0, 5, "completed", "{}", None),
            )
            wal_path = Path(str(self.db_path) + "-wal")
            self.assertTrue(wal_path.exists())
            before_db = self.db_path.read_bytes()
            before_wal = wal_path.read_bytes()
            prog = query_progress(self.db_path, "r-live")
            after_db = self.db_path.read_bytes()
            after_wal = wal_path.read_bytes()
            self.assertEqual(before_db, after_db)
            self.assertEqual(before_wal, after_wal)
            disc = next(s for s in prog["stages"] if s["name"] == "discovery")
            self.assertEqual(disc["completed"], 1)
        finally:
            st.close()


if __name__ == "__main__":
    unittest.main()
