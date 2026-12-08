'''
* Copyright (C) 2026 Intel Corporation.
*
* SPDX-License-Identifier: Apache-2.0
'''

"""
Rolling latency statistics per (workload, model), published once per second
as JSON snapshots that live-metrics/metrics_parser.py serves in GET /metrics.
Standard library only, so it installs into any service image.
"""

import json
import os
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple

WINDOW_SECONDS = 60.0
# First inferences on GPU/NPU include compilation and cache warm-up.
WARMUP_SAMPLES = 3
MAX_SAMPLES = 5000
PUBLISH_INTERVAL_SECONDS = 1.0


def _percentile(sorted_vals: List[float], pct: float) -> float:
    idx = round(pct / 100.0 * (len(sorted_vals) - 1))
    return sorted_vals[min(len(sorted_vals) - 1, max(0, idx))]


class InferenceStats:
    """Latency samples of one model over the last WINDOW_SECONDS."""

    def __init__(self, workload: str, model: str, device: str = "", batch_size: int = 1):
        self.workload = workload
        self.model = model
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self._seen = 0
        # (monotonic_s, utc_second_iso, ms)
        self._samples: Deque[Tuple[float, str, float]] = deque(maxlen=MAX_SAMPLES)
        self._lock = threading.Lock()

    def record(self, ms: float) -> None:
        now = time.monotonic()
        second = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            self._seen += 1
            if self._seen <= WARMUP_SAMPLES:
                return
            self._samples.append((now, second, ms))

    def snapshot(self) -> Dict[str, Any]:
        """
        Summary of the current window. "samples" holds per-second averages
        [[timestamp_iso_utc, ms], ...]; "status" is "idle" when no inference
        ran inside the window.
        """
        cutoff = time.monotonic() - WINDOW_SECONDS
        with self._lock:
            while self._samples and self._samples[0][0] < cutoff:
                self._samples.popleft()
            samples = list(self._samples)
            out: Dict[str, Any] = {
                "workload": self.workload,
                "model": self.model,
                "device": self.device,
                "batch_size": self.batch_size,
                "unit": "ms",
                "window_s": WINDOW_SECONDS,
            }

        if not samples:
            out.update(status="idle", count=0, samples=[])
            return out

        values = sorted(s[2] for s in samples)
        span = samples[-1][0] - samples[0][0]
        per_second: Dict[str, List[float]] = {}
        for _, second, ms in samples:
            bucket = per_second.setdefault(second, [0.0, 0])
            bucket[0] += ms
            bucket[1] += 1

        out.update(
            status="active",
            count=len(values),
            last=round(samples[-1][2], 2),
            avg=round(sum(values) / len(values), 2),
            p50=round(_percentile(values, 50), 2),
            p95=round(_percentile(values, 95), 2),
            p99=round(_percentile(values, 99), 2),
            throughput_per_s=round((len(values) - 1) / span, 2) if span > 0 else 0.0,
            samples=[[ts, round(total / n, 2)] for ts, (total, n) in per_second.items()],
        )
        if self.batch_size > 1:
            out["per_frame_avg"] = round(out["avg"] / self.batch_size, 2)
            out["per_frame_p95"] = round(out["p95"] / self.batch_size, 2)
        return out


_registry: Dict[Tuple[str, str], InferenceStats] = {}
_registry_lock = threading.Lock()
_publisher: Optional[threading.Thread] = None


def get_stats(workload: str, model: str, device: str = "", batch_size: int = 1) -> InferenceStats:
    """Return the stats object for (workload, model), creating it on first use."""
    global _publisher
    with _registry_lock:
        stats = _registry.get((workload, model))
        if stats is None:
            stats = _registry[(workload, model)] = InferenceStats(workload, model, device, batch_size)
        else:
            stats.device = device or stats.device
            stats.batch_size = max(1, int(batch_size))
        directory = os.getenv("INFERENCE_METRICS_DIR")
        if _publisher is None and directory:
            _publisher = threading.Thread(
                target=_publish_loop, args=(directory,), name="inference-metrics", daemon=True
            )
            _publisher.start()
        return stats


def snapshot_all() -> List[Dict[str, Any]]:
    """Snapshots of every model in this process (for services that expose their own endpoint)."""
    with _registry_lock:
        all_stats = list(_registry.values())
    return [stats.snapshot() for stats in all_stats]


def _snapshot_path(directory: str, stats: InferenceStats) -> str:
    safe = lambda name: re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return os.path.join(directory, f"inference_{safe(stats.workload)}__{safe(stats.model)}.json")


def _publish_loop(directory: str) -> None:
    # Keeps writing while idle: the file's mtime tells the collector the service is alive.
    warned = False
    while True:
        time.sleep(PUBLISH_INTERVAL_SECONDS)
        with _registry_lock:
            all_stats = list(_registry.values())
        try:
            for stats in all_stats:
                path = _snapshot_path(directory, stats)
                tmp = f"{path}.tmp"
                with open(tmp, "w") as f:
                    json.dump(stats.snapshot(), f)
                os.replace(tmp, path)  # atomic, so the collector never reads a partial file
            warned = False
        except OSError as exc:
            if not warned:
                print(f"[inference-metrics] cannot write to {directory}: {exc}", flush=True)
                warned = True
