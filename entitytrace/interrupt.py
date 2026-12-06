"""进程级优雅停机控制与信号安装（仅由 CLI run / 非 --rebind describe 启用）。"""
from __future__ import annotations

import contextlib
import math
import os
import signal
import sys
import threading
import time
from typing import Callable, Iterator

DEFAULT_GRACE_SECONDS = 20.0
MIN_GRACE_SECONDS = 0.0
MAX_GRACE_SECONDS = 120.0


def validate_grace_seconds(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("--grace-seconds 须在 0—120 之间")
    val = float(value)
    if not math.isfinite(val) or not (MIN_GRACE_SECONDS <= val <= MAX_GRACE_SECONDS):
        raise ValueError("--grace-seconds 须在 0—120 之间")
    return val


class StopController:
    """线程安全的进程级中断状态控制器。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._reason: str | None = None
        self._grace_seconds: float = DEFAULT_GRACE_SECONDS
        self._grace_deadline: float | None = None
        self._abandoned_inflight: int = 0
        self._signal_count: int = 0
        self._active_inflight: int = 0

    def reset(self, grace_seconds: float = DEFAULT_GRACE_SECONDS) -> None:
        validated = validate_grace_seconds(grace_seconds)
        with self._lock:
            self._event.clear()
            self._reason = None
            self._grace_seconds = validated
            self._grace_deadline = None
            self._abandoned_inflight = 0
            self._signal_count = 0
            self._active_inflight = 0

    def request_stop(self, reason: str = "interrupted", *, grace_seconds: float | None = None) -> int:
        with self._lock:
            self._signal_count += 1
            if not self._event.is_set():
                self._reason = reason
                g = self._grace_seconds if grace_seconds is None else validate_grace_seconds(grace_seconds)
                self._grace_seconds = g
                self._grace_deadline = time.monotonic() + g
                self._event.set()
            return self._signal_count

    def stop_requested(self) -> bool:
        return self._event.is_set()

    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def grace_seconds(self) -> float:
        with self._lock:
            return self._grace_seconds

    def grace_deadline(self) -> float | None:
        with self._lock:
            if not self._event.is_set():
                return None
            if self._grace_deadline is None:
                self._grace_deadline = time.monotonic() + self._grace_seconds
            return self._grace_deadline

    def set_active_inflight(self, count: int) -> None:
        with self._lock:
            self._active_inflight = max(0, int(count))

    def active_inflight(self) -> int:
        with self._lock:
            return self._active_inflight

    def add_abandoned_inflight(self, count: int) -> None:
        if count <= 0:
            return
        with self._lock:
            self._abandoned_inflight += int(count)

    def abandoned_inflight(self) -> int:
        with self._lock:
            return self._abandoned_inflight

    def signal_count(self) -> int:
        with self._lock:
            return self._signal_count


STOP_CONTROLLER = StopController()


def _format_seconds(seconds: float) -> str:
    if float(seconds).is_integer():
        return str(int(seconds))
    return f"{seconds:g}"


def _installable_signals() -> list[int]:
    sigs: list[int] = [signal.SIGINT]
    for name in ("SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None and sig not in sigs:
            sigs.append(sig)
    return sigs


@contextlib.contextmanager
def install_signal_handlers(
    grace_seconds: float = DEFAULT_GRACE_SECONDS,
    *,
    controller: StopController | None = None,
    on_hard_exit: Callable[[int], None] | None = None,
    stream=None,
) -> Iterator[StopController]:
    """在主线程安装 SIGINT / SIGTERM / SIGBREAK（存在时）处理器，退出时恢复原处理器。"""
    ctrl = STOP_CONTROLLER if controller is None else controller
    validated_grace = validate_grace_seconds(grace_seconds)
    ctrl.reset(grace_seconds=validated_grace)
    hard_exit = os._exit if on_hard_exit is None else on_hard_exit

    if threading.current_thread() is not threading.main_thread():
        yield ctrl
        return

    saved: list[tuple[int, object]] = []

    def _handle_signal(signum: int, _frame) -> None:
        count = ctrl.request_stop(f"signal:{signum}")
        out = sys.stderr if stream is None else stream
        if count == 1:
            inflight = ctrl.active_inflight()
            g_str = _format_seconds(ctrl.grace_seconds())
            try:
                out.write(
                    f"收到中断：停止派发新任务，等待 {inflight} 个在途请求收尾（最多 {g_str} 秒）；再按一次立即退出\n"
                )
                out.flush()
            except Exception:
                pass
            return
        try:
            out.write("再次收到中断：立即硬退出（退出码 130）；已落盘断点完好，同命令可续跑\n")
            out.flush()
        except Exception:
            pass
        hard_exit(130)

    for sig in _installable_signals():
        try:
            prev = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
            saved.append((sig, prev))
        except (OSError, ValueError):
            continue
    try:
        yield ctrl
    finally:
        for sig, prev in saved:
            try:
                signal.signal(sig, prev)
            except (OSError, ValueError):
                pass
