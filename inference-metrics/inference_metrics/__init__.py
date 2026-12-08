'''
* Copyright (C) 2026 Intel Corporation.
*
* SPDX-License-Identifier: Apache-2.0
'''

"""
Per-model inference latency for any service that runs a model in-process.

    from inference_metrics import instrument
    compiled = instrument(core.compile_model(model, "GPU"), workload="my-service")

Every call to `compiled(...)` is timed. With INFERENCE_METRICS_DIR set to the
collector's results directory, rolling stats appear under "inference" in
live-metrics' GET /metrics (see live-metrics/README.md).
"""

from .stats import InferenceStats, get_stats, snapshot_all
from .wrapper import InstrumentedModel, instrument

__all__ = ["InferenceStats", "InstrumentedModel", "get_stats", "instrument", "snapshot_all"]
