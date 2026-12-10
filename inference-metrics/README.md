# inference-metrics

A small, standard-library-only Python package for measuring per-model inference latency inside a model service and publishing the measurements to the `performance-tools` live-metrics API.

It works with OpenVINO `CompiledModel` objects and other callable model objects. It does not import OpenVINO, so the same package can be used by services with different runtime versions.

## How It Works

![End-to-end inference metrics flow](inference-metrics-flow.svg)

### 1. Prepare and wrap the model

When a service starts, it loads the model and asks OpenVINO to compile it for a device, such as a CPU, GPU or NPU. The resulting compiled model is ready to run inference.

The service passes that compiled model to `instrument()`:

```python
compiled_model = core.compile_model(ov_model, device)
self.compiled = instrument(
  compiled_model,
  workload="ai-ecg",
  model="hubert_ecg_small_fp16",
)
```

`instrument()` registers statistics under the `(workload, model)` pair and returns an `InstrumentedModel` wrapper. Think of the wrapper as a stopwatch placed around the real model. It holds the compiled model; it does not change it.

### 2. Call the model through the wrapper

The service calls the wrapper just as it would call the original model:

```python
outputs = self.compiled([input_tensor])
```

In Python, calling an object with parentheses runs its `__call__` method. Here, `self.compiled` is the wrapper, so the call runs `InstrumentedModel.__call__()` in `wrapper.py`. Its essential steps are:

```python
start = time.perf_counter()
result = self._compiled_model(*args, **kwargs)
self._stats.record((time.perf_counter() - start) * 1000.0)
return result
```

The wrapper starts the timer, calls the real compiled model with the same input, records the elapsed milliseconds, and returns the model's original result. For example, if the call takes 15 ms, it records a sample of 15 ms. Preprocessing and postprocessing outside the model call are not included. If the model raises an exception, the exception propagates and no timing sample is recorded.

The wrapper also forwards attribute access to the real model. For example, `self.compiled.output(0)` calls the compiled model's `output(0)` method.

### 3. Keep and publish statistics

`InferenceStats` in `stats.py` keeps samples for each `(workload, model)` in a bounded rolling 60-second window. The first three successful calls are skipped as warm-up. Snapshots include the last value, average, p50, p95, p99, calls per second and per-second averages. For a batch, per-frame values are estimates calculated by dividing the batch latency by the configured batch size.

If `INFERENCE_METRICS_DIR` is set, the first registered model starts a background publisher thread in that service process. About once per second, the thread snapshots all registered models and writes one JSON file per model. It writes a temporary file and atomically renames it so the collector does not read a partially written snapshot.

### 4. Collector and UI

The model service and collector mount the same host directory, as shown in [Publish to the Collector](#publish-to-the-collector). The collector reads `inference_*.json` from its `RESULTS_DIR` and includes the snapshots in the `inference` field of its existing `GET /metrics` response. A snapshot not refreshed for 15 seconds is reported as `unavailable`. An application can read that API and display the results in its UI.

```text
Service calls wrapper -> wrapper times real model -> stats stored in memory
  -> publisher thread writes JSON -> collector GET /metrics -> application UI
```

The library itself does not expose a REST endpoint or send network requests. It measures direct calls through the wrapper; calls made using `create_infer_request()` or `AsyncInferQueue` are not intercepted.

## Install

From the performance-tools repository:

```bash
pip install ./inference-metrics
```

Or install directly from Git, replacing the branch with the desired release or commit:

```bash
pip install "git+https://github.com/intel-retail/performance-tools.git@main#subdirectory=inference-metrics"
```

A Docker image build using a Git URL needs `git` installed in the image. For reproducible builds, pin the URL to a commit SHA rather than a moving branch name.

## Use

```python
from openvino import Core
from inference_metrics import instrument

core = Core()
model = core.read_model("model.xml")
compiled = instrument(
    core.compile_model(model, "GPU"),
    workload="image-classifier",
    model="resnet50",
)

result = compiled(input_tensor)
```

`instrument()` accepts these arguments:

| Argument | Required | Meaning |
|---|---:|---|
| `compiled_model` | Yes | Callable model or OpenVINO compiled model |
| `workload` | Yes | Service/workload identifier |
| `model` | No | Model identifier; defaults to the OpenVINO runtime friendly name, or `model` when unavailable |
| `device` | No | Device label; defaults to OpenVINO `EXECUTION_DEVICES`, or an empty string when unavailable |
| `batch_size` | No | Batch size, default `1`; for values above one, per-frame statistics are included |

The wrapper passes through attributes from the wrapped object, so calls such as `.inputs`, `.output(0)` and `.get_property(...)` continue to work. It measures calls made as `compiled_model(inputs)`. Calls made through `create_infer_request()` are not measured by this wrapper.

## Publish to the Collector

Set `INFERENCE_METRICS_DIR` in the model service to the same host directory mounted as the collector's `RESULTS_DIR`:

```yaml
services:
  model-service:
    environment:
      - INFERENCE_METRICS_DIR=/metrics
    volumes:
      - ./metrics:/metrics

  metrics-collector:
    environment:
      - RESULTS_DIR=/tmp/results
    volumes:
      - ./metrics:/tmp/results
```

When `INFERENCE_METRICS_DIR` is unset, no publisher thread or files are created; in-process recording and `snapshot_all()` still work.

## Snapshot Example

A snapshot file is named `inference_<workload>__<model>.json`:

```json
{
  "workload": "rppg",
  "model": "mtts_can",
  "device": "GPU.0",
  "batch_size": 10,
  "unit": "ms",
  "window_s": 60.0,
  "status": "active",
  "count": 35,
  "last": 3.67,
  "avg": 4.4,
  "p50": 4.2,
  "p95": 8.06,
  "p99": 9.2,
  "throughput_per_s": 0.72,
  "samples": [["2026-12-08T12:55:50+00:00", 3.9]],
  "per_frame_avg": 0.44,
  "per_frame_p95": 0.81
}
```

The collector returns a list of these snapshots in `GET /metrics`:

```json
{
  "cpu_utilization": [],
  "mem_bandwidth": [],
  "inference": [
    {
      "workload": "rppg",
      "model": "mtts_can",
      "device": "GPU.0",
      "status": "active",
      "p95": 8.06
    }
  ]
}
```

## API

```python
from inference_metrics import instrument, get_stats, snapshot_all
```

- `instrument(...)` wraps a model and registers its stats.
- `get_stats(workload, model, device="", batch_size=1)` returns the `InferenceStats` instance for that key. Call `.record(ms)` to record a duration manually if a model cannot be wrapped.
- `snapshot_all()` returns snapshots for all models registered in the current process.

Each process should publish a unique `(workload, model)` pair to a shared directory; files with the same pair would overwrite each other. The publisher thread is a daemon and exits with the service process.
