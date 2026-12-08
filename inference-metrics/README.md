# inference-metrics

A small, standard-library-only Python package for measuring per-model inference latency inside a model service and publishing the measurements to the `performance-tools` live-metrics API.

It works with OpenVINO `CompiledModel` objects and other callable model objects. It does not import OpenVINO, so the same package can be used by services with different runtime versions.

## How It Works

1. Wrap a compiled model with `instrument(model, workload=...)`.
2. The wrapper measures each direct model call with `time.perf_counter()` and records its duration. It does not time preprocessing or postprocessing.
3. The package keeps a rolling 60-second window per `(workload, model)`. It skips the first three calls as warm-up and calculates last, average, p50, p95, p99 and throughput statistics. For batches, it also provides per-frame latency.
4. If `INFERENCE_METRICS_DIR` is set, a daemon thread in the service writes one JSON snapshot per registered model every second. It writes to a temporary file and atomically renames it to avoid exposing a partially written snapshot.
5. The live-metrics collector reads `inference_*.json` from its `RESULTS_DIR` and returns them in the `inference` field of `GET /metrics`. A snapshot not refreshed for 15 seconds is reported as `unavailable`.

The library does not expose a REST endpoint or send network requests. The model service writes snapshots to a shared results directory; the collector exposes the data through its existing HTTP API.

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
