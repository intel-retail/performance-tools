"""Unit tests for poi_stream_density.py KPI selection and validity rules."""

import os
import tempfile
import unittest
from unittest import mock

import poi_stream_density as psd


def _sample(id_, start_ms, latency_ms):
    return {"id": id_, "start_ms": start_ms, "end_ms": start_ms + latency_ms,
            "latency_ms": float(latency_ms)}


def _source(samples, since_ms=0, steady_ms=None):
    return psd._bucket_samples(samples, since_ms, steady_ms)


def _alerts(samples):
    data = _source(samples)
    data["total_alerts"] = len(data["samples"])
    return data


class LatencySelectionTest(unittest.TestCase):
    """Cases from poi-reproduce.py: the requested statistic must be honoured."""

    def setUp(self):
        self.bench = psd.StreamDensityBenchmark.__new__(psd.StreamDensityBenchmark)

    def select(self, raw, component=None, metric="max", scope="new_camera"):
        return self.bench._calculate_latency_from_metrics(raw, component, metric, scope)

    def test_camera_vlm_honours_max(self):
        raw = {
            "vlm": _source([_sample("Camera_01-3", 1000, 5), _sample("Camera_01-3", 2000, 15)]),
            "alerts": _alerts([_sample("Camera_01-3", 1000, 100)]),
        }
        sel = self.select(raw, "Camera_01-3")
        self.assertEqual((sel["latency_ms"], sel["source"]), (15.0, "vlm"))
        self.assertEqual(self.select(raw, "Camera_01-3", "avg")["latency_ms"], 10.0)

    def test_aggregate_vlm_honours_max(self):
        raw = {
            "vlm": _source([_sample("person-of-interest", 1000, 5),
                            _sample("person-of-interest", 2000, 15)]),
            "alerts": _alerts([_sample("Camera_01", 1000, 100)]),
        }
        sel = self.select(raw)
        self.assertEqual((sel["latency_ms"], sel["source"]), (15.0, "vlm"))

    def test_alerts_fallback_is_explicit(self):
        raw = {
            "vlm": _source([]),
            "alerts": _alerts([_sample("Camera_01", 1000, 10), _sample("Camera_01", 2000, 100)]),
        }
        sel = self.select(raw, "Camera_01")
        self.assertEqual((sel["latency_ms"], sel["source"]), (100.0, "alerts"))
        self.assertIn("fell back to alerts", sel["reason"])

    def test_camera_ids_match_exactly(self):
        raw = {"vlm": _source([_sample("Camera_01-10", 1000, 900),
                               _sample("Camera_01-1", 1000, 40)])}
        sel = self.select(raw, "Camera_01-1")
        self.assertEqual((sel["latency_ms"], sel["camera"]), (40.0, "Camera_01-1"))

    def test_all_cameras_scope_uses_worst_camera(self):
        raw = {"vlm": _source([
            _sample("person-of-interest", 1000, 70),
            _sample("Camera_01-1", 1000, 70),
            _sample("Camera_01-2", 1000, 30),
        ])}
        sel = self.select(raw, "Camera_01-2", scope="all_cameras")
        self.assertEqual((sel["latency_ms"], sel["camera"]), (70.0, "Camera_01-1"))
        self.assertEqual(sel["sample_count"], 2)

    def test_missing_new_camera_is_not_replaced_by_other_source(self):
        raw = {
            "vlm": _source([_sample("Camera_01-1", 1000, 40)]),
            "alerts": _alerts([_sample("Camera_01-2", 1000, 50)]),
        }
        sel = self.select(raw, "Camera_01-2", scope="all_cameras")
        self.assertIsNone(sel["latency_ms"])
        self.assertEqual(sel["source"], "vlm")
        status, _ = psd._determine_status(sel, True, "Camera_01-2", 4000)
        self.assertEqual(status, psd.STATUS_INVALID)

    def test_silent_active_camera_invalidates_all_cameras_scope(self):
        raw = {"vlm": _source([_sample("Camera_01-3", 1000, 30)])}
        sel = self.bench._calculate_latency_from_metrics(
            raw, "Camera_01-3", "max", "all_cameras", required_cameras={"Camera_01"})
        self.assertIsNone(sel["latency_ms"])
        self.assertIn("Camera_01", sel["reason"])
        self.assertEqual(psd._determine_status(sel, True, "Camera_01-3", 4000)[0],
                         psd.STATUS_INVALID)
        # new_camera scope only requires the added camera.
        sel = self.bench._calculate_latency_from_metrics(
            raw, "Camera_01-3", "max", "new_camera", required_cameras={"Camera_01"})
        self.assertEqual(sel["latency_ms"], 30.0)

    def test_non_positive_camera_is_not_hidden_by_worst_case(self):
        raw = {"vlm": _source([_sample("Camera_01", 1000, 0),
                               _sample("Camera_01-2", 1000, 200)])}
        sel = self.bench._calculate_latency_from_metrics(
            raw, "Camera_01-2", "max", "all_cameras",
            required_cameras={"Camera_01", "Camera_01-2"})
        self.assertIsNone(sel["latency_ms"])
        self.assertIn("Camera_01=0.0", sel["reason"])
        self.assertEqual(psd._determine_status(sel, True, "Camera_01-2", 4000)[0],
                         psd.STATUS_INVALID)

    def test_startup_only_sources_keep_their_evidence(self):
        steady = 10_000
        raw = {
            "vlm": _source([_sample("Camera_01", 1000, 300),
                            _sample("Camera_01", 2000, 300)], steady_ms=steady),
            "alerts": _source([_sample("Camera_01", 1000, 400)], steady_ms=steady),
        }
        sel = self.select(raw, None, scope="all_cameras")
        self.assertEqual(sel["source"], "none")
        self.assertEqual(sel["startup_sample_count"], 2)
        self.assertEqual(sel["startup_sample_count_by_source"], {"vlm": 2, "alerts": 1})
        self.assertEqual(sel["per_camera"],
                         {"Camera_01": {"count": 0, "startup_count": 2, "value_ms": None}})
        self.assertIn("start-up samples only", sel["reason"])

    def test_fallback_keeps_vlm_startup_and_startup_only_cameras(self):
        steady = 10_000
        raw = {
            "vlm": _source([_sample("Camera_01", 1000, 300)], steady_ms=steady),
            "alerts": _source([_sample("Camera_01", 20_000, 400),
                               _sample("Camera_01-2", 1000, 500)], steady_ms=steady),
        }
        sel = self.select(raw, None, scope="all_cameras")
        self.assertEqual((sel["source"], sel["latency_ms"]), ("alerts", 400.0))
        self.assertEqual(sel["startup_sample_count_by_source"], {"vlm": 1, "alerts": 1})
        self.assertEqual(sel["per_camera"]["Camera_01"],
                         {"count": 1, "startup_count": 0, "value_ms": 400.0})
        self.assertEqual(sel["per_camera"]["Camera_01-2"],
                         {"count": 0, "startup_count": 1, "value_ms": None})


class StatusTest(unittest.TestCase):

    def sel(self, latency, count=1):
        return {"latency_ms": latency, "sample_count": count, "reason": "r"}

    def test_statuses(self):
        cases = [
            (self.sel(None, 0), True, "Camera_01", psd.STATUS_INVALID),
            (self.sel(0.0), True, "Camera_01", psd.STATUS_INVALID),
            (self.sel(None, 0), True, None, psd.STATUS_INVALID),
            (self.sel(100.0), False, "Camera_01", psd.STATUS_FAIL),
            (self.sel(None, 0), False, None, psd.STATUS_FAIL),
            (self.sel(4000.0), True, "Camera_01", psd.STATUS_PASS),
            (self.sel(4001.0), True, "Camera_01", psd.STATUS_FAIL),
        ]
        for selection, got_alert, component, expected in cases:
            with self.subTest(selection=selection, got_alert=got_alert):
                status, _ = psd._determine_status(selection, got_alert, component, 4000)
                self.assertEqual(status, expected)


class VlmParserTest(unittest.TestCase):

    def write(self, lines):
        fd, path = tempfile.mkstemp(suffix=".txt")
        with os.fdopen(fd, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        self.addCleanup(os.remove, path)
        return path

    @staticmethod
    def line(id_, event, ts):
        return (f"2026-12-07 08:24:13 - INFO - application=Person-of-Interest "
                f"id={id_} event={event} timestamp_ms={ts}")

    def test_pairs_in_file_order_before_window_filter(self):
        path = self.write([
            self.line("Camera_01", "start", 900),   # frame before the window
            self.line("Camera_01", "end", 1500),
            self.line("Camera_01", "start", 1600),  # orphan: delivery failed
            self.line("Camera_01", "start", 1400),  # later alert, older frame
            self.line("Camera_01", "end", 2000),
        ])
        samples = psd._parse_vlm_metrics_file(path)
        self.assertEqual([s["latency_ms"] for s in samples], [600.0, 600.0])
        stats = psd._bucket_samples(samples, since_ms=1000, steady_ms=None)
        self.assertEqual(stats["ids"]["Camera_01"]["measured"]["count"], 2)

    def test_steady_state_reports_startup_separately(self):
        samples = [_sample("Camera_01", 1000, 9000), _sample("Camera_01", 20000, 500),
                   _sample("Camera_01", 100, 100)]  # completed before iteration
        stats = psd._bucket_samples(samples, since_ms=500, steady_ms=10000)["ids"]["Camera_01"]
        self.assertEqual(stats["measured"]["count"], 1)
        self.assertEqual(stats["measured"]["max_ms"], 500.0)
        self.assertEqual(stats["startup"]["count"], 1)

    def test_other_applications_samples_are_ignored(self):
        path = self.write([
            self.line("Camera_01", "start", 1000),
            self.line("Camera_01", "end", 1300),
            "2026-12-07 08:24:13 - INFO - application=smart-kiosk-v2v "
            "id=Camera_01 event=start timestamp_ms=1000",
            "2026-12-07 08:24:13 - INFO - application=smart-kiosk-v2v "
            "id=Camera_01 event=end timestamp_ms=9000",
        ])
        results_dir = os.path.dirname(path)
        bench = psd.StreamDensityBenchmark.__new__(psd.StreamDensityBenchmark)
        bench.config = psd.BenchmarkConfig(results_dir=results_dir)
        with mock.patch.object(psd, "_find_vlm_metrics_files",
                               side_effect=lambda d: [path] if d == results_dir else []):
            stats = bench._read_vlm_metrics_files(0)["ids"]["Camera_01"]["measured"]
        self.assertEqual((stats["count"], stats["max_ms"]), (1, 300.0))

    def test_alert_counts_are_windowed_per_camera(self):
        alerts = [
            {"timestamp": "2026-01-01T00:00:01Z", "dispatched_at": "2026-01-01T00:00:02Z",
             "match": {"camera_id": "Camera_01-1"}},
            {"timestamp": "2025-12-31T23:59:00Z", "dispatched_at": "2025-12-31T23:59:01Z",
             "match": {"camera_id": "Camera_01-1"}},
        ]
        since = psd._to_epoch_ms(psd.datetime(2026, 1, 1, tzinfo=psd.UTC))
        summary = psd._summarise_alerts(alerts, since, None)
        self.assertEqual(summary["total_alerts"], 1)
        self.assertEqual(summary["alerts_by_camera"], {"Camera_01-1": 1})
        self.assertEqual(summary["ids"]["Camera_01-1"]["measured"]["max_ms"], 1000.0)


class RunStatusTest(unittest.TestCase):
    """An INVALID iteration makes the run INVALID even after earlier passes."""

    def _run(self, raws, **config_overrides):
        results, directory, _ = self._run_with_output(raws, **config_overrides)
        return results, directory

    def _run_with_output(self, raws, scaled=None, wait_for_cameras=None, memory_safe=None,
                         clone_offset=0, **config_overrides):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("benchmark_scale.py", "benchmark_alert.py", "benchmark_reset.py"):
            open(os.path.join(tmp.name, name), "w").close()
        params = dict(results_dir=tmp.name, target_latency_ms=4000,
                      latency_metric="max", max_iterations=3,
                      measure_duration=0, stabilise_duration=0)
        params.update(config_overrides)
        bench = psd.StreamDensityBenchmark(psd.BenchmarkConfig(**params), tmp.name, tmp.name)
        raws = iter(raws)
        scaled = scaled if scaled is not None else []
        wait_for_cameras = wait_for_cameras or (lambda cameras, since: None)
        with mock.patch.multiple(
            bench,
            _get_new_component_name=lambda n: f"Camera_01-{n + clone_offset}" if n > 1 else None,
            _memory_safe=memory_safe or (lambda: True),
            _reset_poi_state=lambda: None,
            _scale_poi=lambda n: scaled.append(n),
            _wait_for_alert_with_retry=lambda c, s: True,
            _wait_for_cameras=wait_for_cameras,
            _collect_raw_metrics=lambda since, steady, end: next(raws),
            _save_raw_evidence=lambda i, raw: None,
            _print_header=lambda: None,
        ), mock.patch.object(psd, "_save_alert_thumbnails"), \
                mock.patch.object(psd.psutil, "cpu_percent", return_value=1.0), \
                mock.patch("builtins.print") as output:
            return bench.run(), tmp.name, output

    def test_camera_barrier_requires_fresh_frames_from_each_camera(self):
        bench = psd.StreamDensityBenchmark.__new__(psd.StreamDensityBenchmark)
        bench.config = psd.BenchmarkConfig(max_alert_wait=6)
        since = psd.datetime(2026, 1, 1, tzinfo=psd.UTC)
        first = {"timestamp": "2026-01-01T00:00:00Z",
                 "dispatched_at": "2026-01-01T00:00:01Z", "camera_id": "A"}
        stale = dict(first, camera_id="B", timestamp="2025-12-31T23:59:59Z")
        with mock.patch.object(psd, "_fetch_alerts_api",
                               side_effect=[[first, stale], [dict(first, camera_id="B")]]), \
                mock.patch.object(psd.time, "sleep") as sleep:
            bench._wait_for_cameras({"A", "B"}, since)
            sleep.assert_called_once_with(3)

    def test_samples_completed_during_collection_are_excluded(self):
        samples = [_sample("A", 1000, 100), _sample("A", 1050, 150)]
        result = psd._bucket_samples(samples, 0, 1000, 1200)
        self.assertEqual(result["ids"]["A"]["measured"]["max_ms"], 100)

    def test_repeated_invalid_steps_down_and_confirms_two_fresh_passes(self):
        good = {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])}
        missing = {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])}
        scaled = []
        results, out_dir, output = self._run_with_output([
            good, missing, missing, good, good,
        ], scaled=scaled)

        statuses = [it["status"] for it in results["iterations"]]
        self.assertEqual(statuses, [psd.STATUS_PASS, psd.STATUS_INVALID,
                                    psd.STATUS_INVALID, psd.STATUS_PASS, psd.STATUS_PASS])
        self.assertEqual([it["num_scenes"] for it in results["iterations"]],
                         [1, 2, 2, 1, 1])
        self.assertEqual(scaled, [1, 2, 2, 1, 1])
        self.assertEqual(results["status"], psd.STATUS_PASS)
        self.assertFalse(results["performance_limit_established"])
        self.assertEqual(results["failed_density"], 2)
        self.assertTrue(results["recovery"]["confirmed"])
        self.assertEqual(results["max_scenes"], 1)
        self.assertEqual(
            [call.args[0] for call in output.call_args_list
             if call.args and str(call.args[0]).startswith("Recovery:")],
            ["Recovery: CONFIRMED"],
        )
        lines = [str(call.args[0]) for call in output.call_args_list if call.args]
        self.assertEqual(sum("Max Scenes:" in line for line in lines), 1)
        self.assertGreater(lines.index("Recovery: CONFIRMED"),
                           max(i for i, line in enumerate(lines) if "SWEEPING-STOP:" in line))
        self.assertTrue(any(f.startswith("poi_stream_density_") for f in os.listdir(out_dir)))

    def test_readiness_timeout_after_pass_uses_same_recovery_protocol(self):
        good = {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])}
        waits = iter([None, psd.CameraReadinessTimeout({"Camera_01-2"}),
                      psd.CameraReadinessTimeout({"Camera_01-2"}),
                      None, None])

        def wait(cameras, since):
            outcome = next(waits)
            if outcome:
                raise outcome

        results, _ = self._run([good, good, good, good, good],
                                  wait_for_cameras=wait)
        self.assertEqual([it["status"] for it in results["iterations"]],
                         [psd.STATUS_PASS, psd.STATUS_INVALID, psd.STATUS_INVALID,
                          psd.STATUS_PASS, psd.STATUS_PASS])
        self.assertIn("startup timeout", results["limit_reason"])
        self.assertTrue(results["recovery"]["confirmed"])

    def test_memory_abort_after_pass_is_invalid(self):
        raw = {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])}
        result, _ = self._run([raw], memory_safe=mock.Mock(side_effect=[True, False]))
        self.assertEqual(result["status"], psd.STATUS_INVALID)
        self.assertIn("memory threshold", result["status_reason"])

    def test_non_positive_latency_on_retry_cannot_step_down(self):
        first = {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])}
        retry = {"vlm": _source([_sample("Camera_01", 1000, 300),
                                 _sample("Camera_01-2", 1000, 0)]), "alerts": _alerts([])}
        result, _ = self._run([first, first, retry, first, first])
        self.assertEqual(result["status"], psd.STATUS_INVALID)
        self.assertFalse(result["recovery"]["confirmed"])

    def test_persistent_timeout_only_stops_for_camera_required_at_next_level(self):
        def raw(n):
            cameras = ["Camera_01"] + [f"Camera_01-{i}" for i in range(2, n + 1)]
            return {"vlm": _source([_sample(c, 1000, 300) for c in cameras]), "alerts": _alerts([])}

        for missing in ("Camera_01", "Camera_01-2"):
            with self.subTest(missing=missing):
                waits = mock.Mock(side_effect=[None] * 3 + [
                    psd.CameraReadinessTimeout({missing}) for _ in range(4)
                ] + [None, None])
                result, _ = self._run([raw(n) for n in (1, 2, 3, 4, 4, 3, 2, 1, 1)],
                                      wait_for_cameras=waits, max_iterations=4)
                if missing == "Camera_01":
                    self.assertEqual(result["status"], psd.STATUS_INVALID)
                    self.assertIn("persistent", result["limit_reason"])
                    self.assertEqual(waits.call_count, 7)
                else:
                    self.assertTrue(result["recovery"]["confirmed"])
                    self.assertEqual(result["max_scenes"], 1)

    def test_failed_confirmation_steps_down_again_and_drops_removed_clones(self):
        def raw(*cameras):
            return {"vlm": _source([_sample(camera, 1000, 300)
                                    for camera in cameras]), "alerts": _alerts([])}

        results, _ = self._run([
            raw("Camera_01"),
            raw("Camera_01", "Camera_01-2"),
            raw("Camera_01", "Camera_01-2"),  # density 3 misses Camera_01-3
            raw("Camera_01", "Camera_01-2"),
            raw("Camera_01"),                 # density 2 confirmation is invalid
            raw("Camera_01"),
            raw("Camera_01"),
        ])
        self.assertEqual([it["num_scenes"] for it in results["iterations"]],
                         [1, 2, 3, 3, 2, 1, 1])
        self.assertEqual(results["status"], psd.STATUS_PASS)
        self.assertEqual(results["max_scenes"], 1)
        self.assertEqual(results["recovery"]["recovered_density"], 1)

    def test_confirmation_ignores_only_startup_samples_of_retired_clones(self):
        base = _sample("Camera_01", 2000, 300)
        first = {"vlm": _source([base]), "alerts": _alerts([])}
        for camera, start, expected in [
            ("Camera_01-3", 900, psd.STATUS_PASS),
            ("Camera_02", 900, psd.STATUS_INVALID),
            ("Camera_01-3", 2000, psd.STATUS_INVALID),
        ]:
            with self.subTest(camera=camera, start=start):
                confirm = {"vlm": _source([base]),
                           "alerts": _source([_sample(camera, start, 300)], steady_ms=1000)}
                result, _ = self._run([first, first, first, confirm, first],
                                      clone_offset=1, max_iterations=2)
                self.assertEqual(result["status"], expected)

    def test_successful_same_level_retry_resolves_invalid_before_stopping(self):
        good = {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])}
        missing = {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])}
        recovered = {"vlm": _source([_sample("Camera_01", 1000, 300),
                                     _sample("Camera_01-2", 1000, 300)]),
                     "alerts": _alerts([])}
        results, _, output = self._run_with_output([good, missing, recovered], max_iterations=2)
        self.assertEqual(results["status"], psd.STATUS_PASS)
        self.assertFalse(results["performance_limit_established"])
        self.assertEqual(
            [call.args[0] for call in output.call_args_list
             if call.args and str(call.args[0]).startswith("Recovery:")],
            ["Recovery: RETRY"],
        )

    def test_valid_target_miss_retry_resolves_parser_but_not_recovery_limit(self):
        good = {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])}
        missing = {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])}
        target_miss = {
            "vlm": _source([_sample("Camera_01", 1000, 5000),
                            _sample("Camera_01-2", 1000, 5000)]),
            "alerts": _alerts([]),
        }
        results, _, output = self._run_with_output([good, missing, target_miss])
        self.assertEqual(results["status"], psd.STATUS_PASS)
        self.assertFalse(results["performance_limit_established"])
        self.assertIn("5000ms > 4000ms", results["limit_reason"])
        self.assertIn(
            "Recovery: RETRY",
            [call.args[0] for call in output.call_args_list if call.args],
        )

    def test_unresolved_invalid_cannot_be_hidden_by_confirmation_target_miss(self):
        good = {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])}
        missing = {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])}
        target_miss = {"vlm": _source([_sample("Camera_01", 1000, 5000)]),
                       "alerts": _alerts([])}
        results, _, output = self._run_with_output([good, missing, missing, target_miss])
        self.assertEqual(results["status"], psd.STATUS_INVALID)
        self.assertFalse(results["met_target"])
        self.assertNotIn(
            "Recovery: CONFIRMED",
            [call.args[0] for call in output.call_args_list if call.args],
        )

    def test_nonrecoverable_invalid_still_invalidates_run(self):
        results, out_dir = self._run([
            {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])},
            {"vlm": _source([_sample("Camera_01", 1000, 0),
                             _sample("Camera_01-2", 1000, 300)]), "alerts": _alerts([])},
        ])

        statuses = [it["status"] for it in results["iterations"]]
        self.assertEqual(statuses, [psd.STATUS_PASS, psd.STATUS_INVALID])
        self.assertEqual(results["status"], psd.STATUS_INVALID)
        self.assertFalse(results["met_target"])
        self.assertEqual(results["max_scenes"], 1)
        self.assertTrue(any(f.startswith("poi_stream_density_") for f in os.listdir(out_dir)))

    def test_baseline_camera_going_silent_invalidates_run(self):
        raws = [
            {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])},
            {"vlm": _source([_sample("Camera_01-2", 1000, 300)]), "alerts": _alerts([])},
        ]
        results, _ = self._run(
            list(raws) + [raws[-1], raws[0], raws[0]], latency_scope="all_cameras"
        )
        failed = results["iterations"][1]
        self.assertEqual(failed["status"], psd.STATUS_INVALID)
        self.assertIn("active camera(s) Camera_01", failed["status_reason"])
        self.assertTrue(results["recovery"]["confirmed"])

        results, _ = self._run(list(raws) + [{"vlm": _source([]), "alerts": _alerts([])}],
                                  latency_scope="new_camera", max_iterations=2)
        self.assertEqual([it["status"] for it in results["iterations"]],
                         [psd.STATUS_PASS, psd.STATUS_PASS])

    def test_every_scaled_camera_is_required(self):
        # Scene increment 2: the second iteration runs Camera_01, -2 and -3,
        # so a silent Camera_01-2 must not let it pass.
        invalid = {"vlm": _source([_sample("Camera_01", 1000, 300),
                                   _sample("Camera_01-3", 1000, 300)]), "alerts": _alerts([])}
        good = {"vlm": _source([_sample("Camera_01", 1000, 300)]), "alerts": _alerts([])}
        results, _ = self._run([
            good, invalid, invalid, good, good,
        ], scene_increment=2)
        failed = results["iterations"][1]
        self.assertEqual(failed["status"], psd.STATUS_INVALID)
        self.assertIn("active camera(s) Camera_01-2", failed["status_reason"])

    def test_baseline_requires_base_camera(self):
        results, _ = self._run([{"vlm": _source([_sample("Camera_02", 1000, 300)]),
                                    "alerts": _alerts([])}], max_iterations=1)
        it = results["iterations"][0]
        self.assertEqual(it["status"], psd.STATUS_INVALID)
        self.assertIn("active camera(s) Camera_01", it["status_reason"])

    def test_startup_only_camera_is_required(self):
        steady = 10_000
        results, _ = self._run([{
            "vlm": _source([_sample("Camera_01", 20_000, 300),
                            _sample("Camera_02", 1000, 300)], steady_ms=steady),
            "alerts": _alerts([]),
        }], max_iterations=1)
        it = results["iterations"][0]
        self.assertEqual(it["status"], psd.STATUS_INVALID)
        self.assertIn("Camera_02", it["status_reason"])
        self.assertEqual(it["per_camera"]["Camera_02"]["startup_count"], 1)

    def _experimental_run(self, vlm_samples, verified=True, **api):
        alerts = _alerts([])
        alerts.update(available=True, truncated=False)
        alerts.update(api)
        with mock.patch.object(psd, "_camera_02_frames", return_value=[]), \
                mock.patch.object(psd, "_frame_coverage", return_value={"verified": verified}), \
                mock.patch.object(psd.time, "sleep"):
            results, _ = self._run([{"vlm": _source(vlm_samples, steady_ms=10000), "alerts": alerts}],
                                   camera_02_policy="verify_frames", measure_duration=120, max_iterations=1)
        return results["iterations"][0]

    def test_verified_background_camera_does_not_add_zero_latency(self):
        it = self._experimental_run([_sample("Camera_01", 20000, 300), _sample("Camera_02", 1000, 700)])
        self.assertEqual(it["status"], psd.STATUS_PASS)
        self.assertEqual(it["latency_ms"], 300)
        self.assertTrue(it["raw_metrics"]["camera_02_health"]["verified_no_event"])
        self.assertIsNone(it["per_camera"]["Camera_02"]["value_ms"])

    def test_no_event_requires_frame_and_alert_evidence(self):
        incomplete = psd._summarise_alerts([{"camera_id": "Camera_02"}], 0, 0)
        for option in ({"verified": False}, {"available": False}, {"truncated": True}, incomplete,
                       {"ids": _alerts([_sample("Camera_02", 20000, 250)])["ids"]}):
            with self.subTest(option=option):
                it = self._experimental_run([_sample("Camera_01", 20000, 300)], **option)
                self.assertEqual(it["status"], psd.STATUS_INVALID)

    def test_final_snapshot_checks_the_requested_limit_before_exempting_camera(self):
        bench = psd.StreamDensityBenchmark.__new__(psd.StreamDensityBenchmark)
        since = psd.datetime(2026, 1, 1, tzinfo=psd.UTC)
        steady = since.replace(second=10)
        end = steady.replace(minute=2)
        startup = {"timestamp": "2026-01-01T00:00:01Z",
                   "dispatched_at": "2026-01-01T00:00:02Z", "camera_id": "Camera_01"}
        for policy, count, limit, truncated in [
            ("strict", 200, 200, True), ("verify_frames", 201, 500, False),
            ("verify_frames", 500, 500, True),
        ]:
            with self.subTest(policy=policy, count=count):
                bench.config = psd.BenchmarkConfig(camera_02_policy=policy)
                with mock.patch.object(bench, "_read_vlm_metrics_files", return_value={}), \
                        mock.patch.object(psd, "_fetch_alerts_api", return_value=[startup] * count) as fetch:
                    raw = bench._collect_raw_metrics(since, steady, end)
                fetch.assert_called_once_with(limit=limit)
                self.assertEqual(raw["alerts"]["truncated"], truncated)
                if policy == "verify_frames":
                    raw["camera_02_health"] = {"verified": True}
                    self.assertEqual(psd._verified_no_event(raw), not truncated)

    def test_monitor_counts_only_timestamped_camera_02_frames(self):
        with mock.patch.object(psd.subprocess, "Popen") as popen:
            proc = popen.return_value.__enter__.return_value
            proc.returncode = 27
            proc.stdout = [b'{"id":"Camera_020","timestamp":"2026-01-01T00:00:00Z"}',
                           b'{"id":"Camera_02","timestamp":"bad"}',
                           b'{"id":"Camera_02","timestamp":"2026-01-01T00:00:01Z"}']
            frames = psd._camera_02_frames(5)
        self.assertEqual([ts for ts, _ in frames], [1767225601000])

    def test_auxiliary_latency_still_counts_and_scaled_camera_is_required(self):
        aux = _sample("Camera_02", 20000, 4500)
        it = self._experimental_run([_sample("Camera_01", 20000, 300), aux])
        self.assertEqual(it["status"], psd.STATUS_FAIL)
        self.assertEqual(it["latency_ms"], 4500)
        self.assertEqual(self._experimental_run([aux])["status"], psd.STATUS_INVALID)

    def test_late_frames_are_diagnostic_only(self):
        frames = [(1000, 1100), (2600, 3000), (2600, 10100), (7000, 10000),
                  (9000, 15100), (9000, 15101), (9500, 16000), (10000, 10001)]
        health = psd._frame_coverage(frames, 0, 10000)
        self.assertFalse(health["verified"])
        self.assertEqual(health["capture_gap_ms"], 7400)
        self.assertEqual(psd._late_frame_diagnostics(frames, 0, 10000, 6),
                         {"tail_seconds": 6, "late_frames": 2, "last_late_capture_before_end_ms": 1000})

    def test_tail_extends_monitor_only(self):
        raw = {"vlm": _source([_sample("Camera_01", 20000, 300)], steady_ms=10000),
               "alerts": _alerts([])}
        with mock.patch.object(psd, "_camera_02_frames", return_value=[]) as monitor, \
                mock.patch.object(psd.time, "sleep") as sleep:
            results, _ = self._run([raw], camera_02_policy="verify_frames",
                                   camera_02_tail_seconds=6, measure_duration=120, max_iterations=1)
        monitor.assert_called_once_with(126)
        sleep.assert_any_call(120)
        self.assertEqual(results["status"], psd.STATUS_INVALID)
        self.assertEqual(raw["camera_02_health"]["late_frames"], 0)

    def test_frame_coverage_distinguishes_delivery_delay_and_window_edges(self):
        health = psd._frame_coverage([(1000, 1100), (5000, 6726), (9000, 9100)], 0, 10000)
        self.assertFalse(health["verified"])
        self.assertEqual((health["receipt_gap_ms"], health["receipt_gap_at"]), (5626, "internal"))
        self.assertEqual(health["capture_gap_ms"], 4000)
        health = psd._frame_coverage([(4000, 5000), (5000, 6000)], 0, 10000)
        self.assertTrue(health["verified"])
        self.assertEqual((health["capture_gap_ms"], health["capture_gap_at"]), (5000, "trailing"))
        self.assertEqual((health["receipt_gap_ms"], health["receipt_gap_at"]), (5000, "leading"))

    def test_frame_coverage_rejects_gaps_stale_replay_and_late_arrivals(self):
        frames = [(1000, 1200), (5000, 5200), (9000, 9200)]
        self.assertTrue(psd._frame_coverage(frames, 0, 10000)["verified"])
        for broken in ([], frames[:1] * 10, frames[::2], [(-1000, 0), (5100, 5200)],
                       [(1000, 1200), (5000, 8800), (9000, 9200)],
                       [(1000, 1200), (4900, 5100), (9000, 10000)]):
            self.assertFalse(psd._frame_coverage(broken, 0, 10000)["verified"])


if __name__ == "__main__":
    unittest.main()
