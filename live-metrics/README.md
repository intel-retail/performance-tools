# live-metrics

A small HTTP API that turns the flat files written by
`docker/scripts/collect_platform.sh`, `collect_gpu.sh` and `collect_npu.py`
into a live, pollable JSON time series (CPU / GPU / NPU / memory / power /
memory bandwidth).

`performance-tools` already ran those collectors inside a privileged Docker
container (`docker/Dockerfile` + `docker/docker-compose.yaml`, used today by
`loss-prevention` as a submodule) for **offline benchmarking** --
`benchmark-scripts/consolidate_multiple_run_of_metrics.py` only parses the
results *after* a run finishes. `live-metrics/` adds a second way to consume
the same collectors: a **live HTTP API** (`metrics_api.py` /
`metrics_parser.py`), served from inside the same container via an
additional `supervisord` program, so a UI can poll `GET /metrics`
continuously while the collectors keep running -- not just after a
benchmark completes.

Both use cases run **the exact same collector scripts** under
`docker/scripts/` -- `live-metrics/` only adds a reader on top, it doesn't
change what's collected or how.

## Running it

```bash
cd docker
log_dir=./results docker compose build   # picks up live-metrics/ automatically, see docker/Dockerfile
log_dir=./results docker compose up -d
curl http://localhost:9000/metrics | jq
```
`docker-compose.yaml` uses `network_mode: host`, so port 9000 is reachable
directly on the host once the container is up — no port publishing needed.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `RESULTS_DIR` | `/tmp/results` | Where the collectors write, and where `metrics_parser.py` reads from. |
| `NPU_LOG` | `${RESULTS_DIR}/npu_usage.csv` | Override if you need the NPU CSV somewhere else. |
| `METRICS_HTTP_PORT` | `9000` | Port `metrics_api.py` listens on. |
| `DEVICE_CONFIG_PATH` | unset | Optional path to a `KEY=VALUE` file for `GET /device-config`; returns `{}` if unset. |
| `QMASSA_CYCLE_SECONDS` | `0` (disabled) | If set > 0, `collect_gpu.sh` restarts qmassa every N seconds and deletes its output file first, keeping the JSON bounded for long-running live dashboards. `0` reproduces the original, unbounded, single-invocation behavior used by existing offline-benchmarking consumers. **Set this for any 24/7 live-dashboard deployment** (e.g. `180`) -- qmassa never rotates its own output file, and it will otherwise grow unbounded (observed ~600 MB/hour in one production deployment). |
| `METRICS_GPU_MAX_JSON_MB` | `256` | `build_gpu_series()` refuses to `json.load()` a qmassa file larger than this (defense in depth alongside `QMASSA_CYCLE_SECONDS`). |
| `METRICS_GPU_MAX_POINTS` | `300` | Caps how many qmassa samples are parsed per request (only the tail is ever plotted). |

## Endpoints

| Method & path | Returns |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `GET /metrics` | `{"cpu_utilization": [...], "gpu_utilization": [...], "npu_utilization": [...], "memory": [...], "power": [...], "mem_bandwidth": [...], "inference": [...]}` |
| `GET /platform-info` | `{"Processor": "...", "iGPU": "...", "NPU": "...", "Memory": "...", "Storage": "..."}` |
| `GET /memory` | Latest single memory snapshot |
| `GET /device-config` | `{}` unless `DEVICE_CONFIG_PATH` is set (see above) |

`mem_bandwidth` rows are `[timestamp_iso, read_gbps, write_gbps]`: DRAM traffic from
the per-socket `READ` / `WRITE` columns of `pcm.csv` (Intel PCM, 1 s samples, summed over
sockets). The general `pcm` collector runs on every CPU, so this works on client parts
(e.g. Core Ultra, where CPU, iGPU and NPU share DRAM) as well as Xeon. It is `[]` when
PCM has no memory-controller access.

## Per-model inference latency

`inference` in `GET /metrics` lists one entry per model that a service runs in-process. The
collectors cannot see inside a service, so the service reports its own latency through the
small `inference-metrics` library (`inference-metrics/` in this repository, standard library
only).

1. Install the library in the service image:

   ```bash
   pip install "git+https://github.com/intel-retail/performance-tools@main#subdirectory=inference-metrics"
   ```

2. Wrap the compiled model once. Every call to it is then timed:

   ```python
   from inference_metrics import instrument

   compiled = instrument(core.compile_model(model, "GPU"), workload="my-service")
   result = compiled(inputs)
   ```

   `instrument()` also takes `model=` (default: the model's friendly name), `device=`
   (default: OpenVINO's `EXECUTION_DEVICES`, e.g. `GPU.0`) and `batch_size=` (adds per-frame
   numbers). It works with any callable, not only OpenVINO. Use a different `workload` or
   `model` for each model; two processes must not share the same pair.

3. Mount the collector's results directory into the service and point the library at it:

   ```yaml
   environment:
     - INFERENCE_METRICS_DIR=/metrics
   volumes:
     - ./results:/metrics      # the same host folder the collector mounts as RESULTS_DIR
   ```

The library keeps the last 60 s of samples (the first 3 calls are skipped as warm-up) and
rewrites `inference_<workload>__<model>.json` in that directory once per second. Without
`INFERENCE_METRICS_DIR` it writes nothing, and `inference_metrics.snapshot_all()` still returns
the same data in-process.

Each entry in `inference`:

```json
{
  "workload": "rppg", "model": "mtts_can", "device": "GPU.0", "batch_size": 10,
  "unit": "ms", "window_s": 60.0, "status": "active", "count": 58,
  "last": 3.5, "avg": 4.4, "p50": 4.1, "p95": 8.0, "p99": 9.2, "throughput_per_s": 0.97,
  "samples": [["2026-12-08T10:15:01+00:00", 3.8], ["2026-12-08T10:15:02+00:00", 3.5]],
  "per_frame_avg": 0.44, "per_frame_p95": 0.8
}
```

`status` is `active`, `idle` (no inference in the last 60 s) or `unavailable` (the snapshot
was not refreshed for 15 s, so the service has stopped). `samples` are per-second averages.