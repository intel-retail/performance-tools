'''
* Copyright (C) 2026 Intel Corporation.
*
* SPDX-License-Identifier: Apache-2.0
'''

"""Times every call to a compiled model. Duck-typed: no OpenVINO import."""

import time
from typing import Any, Optional

from .stats import InferenceStats, get_stats


class InstrumentedModel:
    """Callable proxy for a compiled model; everything except the call is passed through."""

    def __init__(self, compiled_model: Any, stats: InferenceStats):
        self._compiled_model = compiled_model
        self._stats = stats

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = self._compiled_model(*args, **kwargs)
        self._stats.record((time.perf_counter() - start) * 1000.0)
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._compiled_model, name)


def _model_name(compiled_model: Any) -> str:
    try:
        return compiled_model.get_runtime_model().get_friendly_name() or "model"
    except Exception:
        return "model"


def _execution_devices(compiled_model: Any) -> str:
    # The device(s) OpenVINO actually runs on, e.g. "GPU.0" (differs from the request with AUTO).
    try:
        return ",".join(compiled_model.get_property("EXECUTION_DEVICES"))
    except Exception:
        return ""


def instrument(
    compiled_model: Any,
    workload: str,
    model: Optional[str] = None,
    device: Optional[str] = None,
    batch_size: int = 1,
) -> InstrumentedModel:
    """
    Wrap a compiled model (an OpenVINO CompiledModel, or any callable) so each
    call is timed under (workload, model). `model` and `device` default to
    what the compiled model reports. Only direct calls are timed; requests
    made through create_infer_request() are not.
    """
    stats = get_stats(
        workload,
        model or _model_name(compiled_model),
        device or _execution_devices(compiled_model),
        batch_size,
    )
    return InstrumentedModel(compiled_model, stats)
