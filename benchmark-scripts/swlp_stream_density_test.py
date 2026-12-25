# SPDX-License-Identifier: Apache-2.0

import json
import io
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import yaml

import swlp_stream_density as sad


class SADWindowTest(unittest.TestCase):
    def test_failed_scene_import_stops_before_reload(self):
        with ExitStack() as stack:
            for helper in ("_set_stream_density", "_generate_cameras_override", "_reinit_env",
                           "_generate_dlstreamer_config", "_docker_compose", "_wait_for_web_healthy",
                           "_run_cmd", "_delete_cloned_scenes"):
                stack.enter_context(patch.object(sad, helper))
            stack.enter_context(patch.object(sad, "_read_base_config", return_value={"scene_name": "shop"}))
            run = stack.enter_context(patch.object(sad.subprocess, "run"))
            run.side_effect = [
                sad.subprocess.CompletedProcess([], 0),
                sad.subprocess.CompletedProcess([], 0),
                sad.subprocess.CompletedProcess([], 0, stdout="importer-id\n"),
                sad.subprocess.CompletedProcess([], 0, stdout="1\n"),
            ]
            with self.assertRaisesRegex(RuntimeError, "Scene import failed: 1"):
                sad._scale_pipeline_services("/test", 2)
            self.assertEqual(run.call_args.args[0], ["docker", "wait", "importer-id"])

    def test_scaled_subscriptions_follow_selected_scenario_and_reset(self):
        with tempfile.TemporaryDirectory() as root:
            docker = Path(root, "docker")
            docker.mkdir()
            zone = Path(root, "zone_config.json")
            zone.write_text(json.dumps({"scene_name": "Blue Shop",
                                        "cameras": [{"name": "aisle", "video": "a.mp4"}]}))
            source = zone.with_name("scene-config.yaml")
            scene = {"scene_name": "Blue Shop", "cameras": ["aisle"], "zones": {"A": "CHECKOUT"},
                     "scene_zip": "shop.zip", "sample_video_urls": {"aisle": "file:///a.mp4"}}
            original = {"scenes": [scene], "mqtt": {"port": 1883}}
            source.write_text(yaml.safe_dump(original))
            with patch.dict(sad.os.environ, ZONE_CONFIG=str(zone)):
                for n in (1, 2, 3, 2, 1):
                    sad._generate_cameras_override(root, n)
                    services = yaml.safe_load((docker / "docker-compose.cameras.yaml").read_text())["services"]
                    sus = services["scene-understanding-service"]
                    if n == 1:
                        self.assertNotIn("volumes", sus)
                        continue
                    path, target, mode = sus["volumes"][0].split(":")
                    self.assertEqual((target, mode), ("/app/configs/scene-config.yaml", "ro"))
                    cfg = yaml.safe_load(Path(path).read_text())
                    self.assertEqual(cfg["mqtt"], original["mqtt"])
                    self.assertEqual(len(cfg["scenes"]), n)
                    self.assertEqual(cfg["scenes"][0], scene)
                    clone = cfg["scenes"][-1]
                    self.assertEqual(clone["scene_name"], f"Blue Shop-{n}")
                    self.assertEqual(clone["scene_zip"], f"blue-shop-{n}.zip")
                    self.assertEqual(clone["cameras"], [f"aisle-{n}"])
                    self.assertEqual(clone["sample_video_urls"], {f"aisle-{n}": "file:///a.mp4"})
                    self.assertEqual(clone["zones"], scene["zones"])
                sad._clean_cameras_override(root)
                self.assertFalse((docker / "scene-config.density.yaml").exists())
                self.assertEqual(yaml.safe_load(source.read_text()), original)

    def test_mismatched_scene_fails_before_scaling(self):
        with tempfile.TemporaryDirectory() as root:
            zone = Path(root, "zone_config.json")
            zone.with_name("scene-config.yaml").write_text("scenes: [{scene_name: other, cameras: [cam]}]")
            with patch.dict(sad.os.environ, ZONE_CONFIG=str(zone)), self.assertRaises(ValueError):
                sad._scaled_scene_config(root, {"scene_name": "shop", "camera_name": "cam"}, 2)

    def test_scaled_cameras_avoid_profiled_service_and_keep_rtsp_paths(self):
        base = {"camera_name": "aisle", "video_file": "sample.mp4"}
        with tempfile.TemporaryDirectory() as root, patch.object(sad, "_read_base_config", return_value=base):
            docker = Path(root, "docker")
            docker.mkdir()
            for scenes in (2, 3, 1):
                with self.subTest(scenes=scenes):
                    sad._generate_cameras_override(root, scenes)
                    override = (docker / "docker-compose.cameras.yaml").read_text()
                    self.assertNotIn("\n  lp-cams-2:", override)
                    self.assertEqual(override.count("rtsp://"), scenes - 1)
                    for i in range(2, scenes + 1):
                        self.assertIn(f'rtsp://mediaserver:8554/aisle-{i}"', override)

    def test_only_complete_unambiguous_scene_pairs_in_window(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        end = start + timedelta(seconds=40)

        def request(scene, second):
            return {"event": "Published BA request", "scene_id": scene,
                    "last_frame_ts": (start + timedelta(seconds=second)).isoformat()}

        def reply(second, **fields):
            return {"event": "BA queue: status update",
                    "timestamp": (start + timedelta(seconds=second)).isoformat(), **fields}

        events = [request("A", -1), reply(1), request("A", 2), request("B", 3),
                  reply(4), reply(5), request("A", 6), reply(7),
                  request("B", 8), reply(10, scene_id="B"), request("B", 39), reply(40)]
        with patch.object(sad.subprocess, "run") as run:
            run.return_value.stdout = "\n".join(
                json.dumps(dict(e, person_id=1, region_id="r")) for e in events)
            stats, counts = sad._collect_latency_from_docker_logs(start, end)
        self.assertEqual(counts, {"A": 1, "B": 1})
        self.assertEqual(stats["e2e_latency_avg_ms"], 1500)

    def test_file_latency_excludes_warmup_and_late_completions(self):
        with tempfile.TemporaryDirectory() as root:
            log = Path(root, "vlm_application_metrics_test.txt")
            log.write_text("".join(
                f"application=Scene-Understanding-Service id=suspcious-activity event={event} timestamp_ms={ts}\n"
                for a, b in [(100, 1100), (1200, 1500), (1550, 2000)]
                for event, ts in [("start", a), ("end", b)]))
            stats = sad._collect_latency_from_files(
                root, datetime.fromtimestamp(1, timezone.utc), datetime.fromtimestamp(2, timezone.utc))
        self.assertEqual(sad._extract_latency_value(stats, "max"), 300)
        self.assertEqual(stats["vlm_pair_count"], 1)

    def test_mtl_overlap_cannot_create_a_145_ms_pair(self):
        with tempfile.TemporaryDirectory() as root:
            log = Path(root, "vlm_application_metrics_test.txt")
            log.write_text("".join(
                f"application=Scene-Understanding-Service id=suspcious-activity event={event} timestamp_ms={ts}\n"
                for a, b in [(1797858588595, 1797858598811), (1797858598666, 1797858609937),
                             (1797858620829, 1797858630687)]
                for event, ts in [("start", a), ("end", b)]))
            start = datetime.fromisoformat("2026-12-21T14:09:55.096334+01:00")
            stats = sad._collect_latency_from_files(root, start, start + timedelta(seconds=40))
            self.assertEqual(stats["vlm_pair_count"], 1)
            self.assertEqual(sad._extract_latency_value(stats, "max"), 9858)

    def test_overlap_excludes_both_candidates_not_independent_pairs(self):
        with tempfile.TemporaryDirectory() as root:
            log = Path(root, "vlm_application_metrics_test.txt")
            log.write_text("".join(
                f"application=Scene-Understanding-Service id=suspicious-activity event={event} timestamp_ms={ts}\n"
                for event, ts in [("start", 1000), ("end", 1500), ("start", 1300), ("end", 2000),
                                  ("start", 2100), ("start", 2200), ("end", 2300), ("end", 2400),
                                  ("start", 2500), ("end", 2700)]))
            start = datetime.fromtimestamp(1, timezone.utc)
            stats = sad._collect_latency_from_files(root, start, start + timedelta(seconds=40))
            self.assertEqual(stats["vlm_pair_count"], 1)
            self.assertEqual(sad._extract_latency_value(stats, "max"), 200)

    def test_only_active_file_counts_and_count_is_not_latency(self):
        with tempfile.TemporaryDirectory() as root:
            scene = Path(root, "swlp")
            archive = scene / "archived_previous"
            archive.mkdir(parents=True)
            log = scene / "vlm_application_metrics_test.txt"
            log.write_text("".join(
                f"application=Scene-Understanding-Service id=suspicious-activity event={event} timestamp_ms={ts}\n"
                for a in (1000, 1100, 1200)
                for event, ts in [("start", a), ("end", a + 2)]))
            start = datetime.fromtimestamp(1, timezone.utc)
            end = start + timedelta(seconds=40)
            stats = sad._collect_latency_from_files(root, start, end)
            self.assertEqual(stats["vlm_pair_count"], 3)
            for metric in ("max", "avg"):
                self.assertEqual(sad._extract_latency_value(stats, metric), 2)
            log.rename(archive / log.name)
            self.assertEqual(sad._extract_latency_value(
                sad._collect_latency_from_files(root, start, end), "max"), 0)

    def test_queue_latency_cannot_replace_missing_vlm(self):
        for metric in ("max", "avg"):
            stats = {"e2e_latency_max_ms": 2336, "e2e_latency_avg_ms": 1867}
            self.assertEqual(sad._extract_latency_value(stats, metric), 0)

    def test_no_vlm_retries_without_scaling(self):
        with tempfile.TemporaryDirectory() as root:
            bench = sad.SADStreamDensity(root, 10000, "max", 1, 60, 40, root, 5)
            with patch.object(sad, "_docker_compose"), patch.object(sad, "_clean_metrics"), \
                    patch.object(sad, "_wait_for_ovms_ready", return_value=True), \
                    patch.object(sad, "_scale_pipeline_services") as scale, \
                    patch.object(sad, "_wait_for_scenes", return_value={"A"}), \
                    patch.object(sad, "_collect_latency_from_docker_logs",
                                 return_value=({"e2e_latency_count": 4}, {"A": 4})), \
                    patch.object(sad, "_collect_latency_from_files",
                                 return_value={"vlm_pair_count": 0}), \
                    patch.object(bench, "_memory_safe", return_value=True), \
                    patch.object(sad.time, "sleep"), patch.object(sad.psutil, "cpu_percent", return_value=0):
                with self.assertRaisesRegex(RuntimeError, "SAD inconclusive"):
                    bench.run()
            self.assertEqual([call.args[1] for call in scale.call_args_list], [1, 1, 1])

    def test_wcl_above_target_preserves_two_in_window_pairs_and_stops(self):
        with tempfile.TemporaryDirectory() as root:
            log = Path(root, "vlm_application_metrics_test.txt")
            log.write_text("".join(
                f"application=Scene-Understanding-Service id=suspcious-activity event={event} timestamp_ms={ts}\n"
                for a, b in [(1796909571802, 1796909582899), (1796909602935, 1796909613732),
                             (1796909620702, 1796909632363), (1796909632704, 1796909644027)]
                for event, ts in [("start", a), ("end", b)]))
            start = datetime.fromisoformat("2026-12-10T14:33:39.967+01:00")
            bench = sad.SADStreamDensity(root, 10000, "max", 1, 60, 40, root, 5)
            with patch.object(sad, "_docker_compose"), patch.object(sad, "_clean_metrics"), \
                    patch.object(sad, "_wait_for_ovms_ready", return_value=True), \
                    patch.object(sad, "_scale_pipeline_services") as scale, \
                    patch.object(sad, "_wait_for_scenes", return_value={"A"}), \
                    patch.object(sad, "_collect_latency_from_docker_logs",
                                 return_value=({"e2e_latency_count": 8}, {"A": 8})), \
                    patch.object(bench, "_memory_safe", return_value=True), \
                    patch.object(sad.time, "sleep"), patch.object(sad.psutil, "cpu_percent", return_value=0), \
                    patch.object(sad, "datetime", wraps=datetime) as clock:
                clock.now.side_effect = [start, start + timedelta(seconds=40), start, start]
                result = bench.run()
            self.assertEqual(scale.call_count, 1)
            self.assertFalse(result.met_target)
            self.assertEqual(result.max_scenes, 0)
            self.assertEqual(result.iterations[0].latency_ms, 11492)
            self.assertEqual(result.iterations[0].latency_details["vlm_pair_count"], 2)
            self.assertEqual(result.iterations[0].actual_samples, 8)
            data = json.loads(next(Path(root).glob("swlp_stream_density_*.json")).read_text())
            self.assertNotIn("performance_limit_established", data)

    def test_iteration_cap_pass_does_not_claim_a_performance_limit(self):
        with tempfile.TemporaryDirectory() as root:
            start = datetime(2026, 1, 1, tzinfo=timezone.utc)
            bench = sad.SADStreamDensity(root, 10000, "max", 1, 60, 40, root, 1)
            with patch.object(sad, "_docker_compose"), patch.object(sad, "_clean_metrics"), \
                    patch.object(sad, "_wait_for_ovms_ready", return_value=True), \
                    patch.object(sad, "_scale_pipeline_services"), \
                    patch.object(sad, "_wait_for_scenes", return_value={"A"}), \
                    patch.object(sad, "_collect_latency_from_docker_logs",
                                 return_value=({"e2e_latency_count": 4}, {"A": 4})), \
                    patch.object(sad, "_collect_latency_from_files",
                                 return_value={"vlm_SAD_avg_ms": 7000, "vlm_pair_count": 1}), \
                    patch.object(bench, "_memory_safe", return_value=True), \
                    patch.object(sad.time, "sleep"), patch.object(sad.psutil, "cpu_percent", return_value=0), \
                    patch.object(sad, "datetime", wraps=datetime) as clock:
                clock.now.side_effect = [
                    start, start + timedelta(seconds=40), start + timedelta(seconds=41),
                    start + timedelta(seconds=42),
                ]
                result = bench.run()
            self.assertIsNone(result.performance_limit_established)
            data = json.loads(next(Path(root).glob("swlp_stream_density_*.json")).read_text())
            self.assertNotIn("performance_limit_established", data)

    def test_repeated_scene_timeout_recovers_and_confirms_without_recalibrating_baseline(self):
        with tempfile.TemporaryDirectory() as root:
            bench = sad.SADStreamDensity(root, 10000, "max", 1, 60, 40, root, 5)
            start = datetime(2026, 1, 1, tzinfo=timezone.utc)
            with patch.object(sad, "_docker_compose"), patch.object(sad, "_clean_metrics"), \
                    patch.object(sad, "_wait_for_ovms_ready", return_value=True), \
                    patch.object(sad, "_scale_pipeline_services") as scale, \
                    patch.object(sad, "_wait_for_scenes", side_effect=[
                        {"A"}, TimeoutError("1/2"), TimeoutError("1/2"), {"A"}, {"A"}]), \
                    patch.object(sad, "_collect_latency_from_docker_logs",
                                 return_value=({"e2e_latency_count": 4}, {"A": 4})), \
                    patch.object(sad, "_collect_latency_from_files",
                                 return_value={"vlm_SAD_avg_ms": 7529, "vlm_pair_count": 1}), \
                    patch.object(bench, "_memory_safe", return_value=True), \
                    patch.object(sad.time, "sleep"), patch.object(sad.psutil, "cpu_percent", return_value=0), \
                    patch.object(sad, "datetime", wraps=datetime) as clock:
                clock.now.side_effect = [
                    t for _ in range(3)
                    for t in (start, start + timedelta(seconds=40), start)
                ] + [start]
                output = io.StringIO()
                with redirect_stdout(output):
                    result = bench.run()
            self.assertEqual([call.args[1] for call in scale.call_args_list], [1, 2, 2, 1, 1])
            self.assertEqual(result.max_scenes, 1)
            self.assertEqual(result.recovery_reason, "repeated_scene_readiness_timeouts")
            self.assertEqual(result.recovery_failed_density, 2)
            self.assertEqual(result.recovery_confirmed_density, 1)
            self.assertFalse(result.performance_limit_established)
            self.assertEqual(result.iterations[0].expected_samples, 4)
            self.assertEqual(output.getvalue().count("Recovery: CONFIRMED"), 1)
            self.assertEqual(output.getvalue().count("Max Scenes:"), 1)
            data = json.loads(next(Path(root).glob("swlp_stream_density_*.json")).read_text())
            self.assertEqual(data["recovery_reason"], "repeated_scene_readiness_timeouts")
            self.assertEqual(data["failed_density"], 2)
            self.assertEqual(data["confirmed_density"], 1)
            self.assertFalse(data["performance_limit_established"])
            self.assertEqual(data["recovery"], {
                "reason": "repeated_scene_readiness_timeouts",
                "failed_density": 2,
                "confirmed_density": 1,
                "performance_limit_established": False,
            })
            self.assertEqual(len(data["iterations"]), 1)
            self.assertEqual(len(data["recovery_evidence"]), 3)

    def test_readiness_timeout_without_earlier_pass_does_not_recover(self):
        with tempfile.TemporaryDirectory() as root:
            bench = sad.SADStreamDensity(root, 10000, "max", 1, 60, 40, root, 5)
            output = io.StringIO()
            with patch.object(sad, "_docker_compose"), patch.object(sad, "_clean_metrics"), \
                    patch.object(sad, "_wait_for_ovms_ready", return_value=True), \
                    patch.object(sad, "_scale_pipeline_services") as scale, \
                    patch.object(sad, "_wait_for_scenes", side_effect=TimeoutError("0/1")), \
                    patch.object(bench, "_memory_safe", return_value=True), \
                    patch.object(bench, "_recover") as recover, patch.object(sad.time, "sleep"), \
                    redirect_stdout(output):
                with self.assertRaisesRegex(TimeoutError, "0/1"):
                    bench.run()
            self.assertEqual([call.args[1] for call in scale.call_args_list], [1])
            recover.assert_not_called()
            self.assertNotIn("Recovery:", output.getvalue())

    def test_unsuccessful_recovery_confirmations_are_retained_and_not_reported(self):
        with tempfile.TemporaryDirectory() as root:
            bench = sad.SADStreamDensity(root, 10000, "max", 1, 60, 40, root, 5)
            start = datetime(2026, 1, 1, tzinfo=timezone.utc)
            output = io.StringIO()
            with patch.object(sad, "_docker_compose"), patch.object(sad, "_clean_metrics"), \
                    patch.object(sad, "_wait_for_ovms_ready", return_value=True), \
                    patch.object(sad, "_scale_pipeline_services") as scale, \
                    patch.object(sad, "_wait_for_scenes", side_effect=[
                        {"A"}, TimeoutError("1/2"), TimeoutError("1/2"),
                        {"A"}, {"A"}, {"A"}, {"A"}]), \
                    patch.object(sad, "_collect_latency_from_docker_logs",
                                 return_value=({"e2e_latency_count": 4}, {"A": 4})), \
                    patch.object(sad, "_collect_latency_from_files", side_effect=[
                        {"vlm_SAD_avg_ms": 7000, "vlm_pair_count": pair}
                        for pair in (1, 0, 0, 0, 0)]), \
                    patch.object(bench, "_memory_safe", return_value=True), \
                    patch.object(sad.time, "sleep"), patch.object(sad.psutil, "cpu_percent", return_value=0), \
                    patch.object(sad, "datetime", wraps=datetime) as clock, redirect_stdout(output):
                clock.now.side_effect = [
                    t for _ in range(5)
                    for t in (start, start + timedelta(seconds=40), start)
                ]
                with self.assertRaisesRegex(RuntimeError, "recovery inconclusive"):
                    bench.run()
            self.assertEqual([call.args[1] for call in scale.call_args_list],
                             [1, 2, 2, 1, 1, 1, 1])
            self.assertNotIn("Recovery: CONFIRMED", output.getvalue())
            diagnostic = json.loads(next(Path(root).glob("sad_incomplete_*.json")).read_text())
            self.assertEqual(diagnostic["status"], "recovery_inconclusive")
            self.assertFalse(diagnostic["performance_limit_established"])
            self.assertEqual(len(diagnostic["evidence"]), 5)
            self.assertTrue(diagnostic["evidence"][0]["passed"])
            self.assertTrue(all(not item["passed"] for item in diagnostic["evidence"][1:]))

    def test_unrelated_recovery_exception_propagates_without_changing_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            bench = sad.SADStreamDensity(root, 10000, "max", 1, 60, 40, root, 5)
            failed = sad.IterationResult(num_scenes=2, latency_ms=0, passed=False)
            result = sad.StreamDensityResult(evidence=[failed])
            selected = {2: failed}
            with patch.object(bench, "_memory_safe", return_value=True), \
                    patch.object(sad, "_clean_metrics"), \
                    patch.object(sad, "_scale_pipeline_services",
                                 side_effect=OSError("pipeline control failed")):
                with self.assertRaisesRegex(OSError, "pipeline control failed"):
                    bench._recover(result, selected, {1}, 0.1, "test_reason", 2)
            self.assertEqual(result.evidence, [failed])
            self.assertFalse(result.evidence[0].passed)
            self.assertFalse(list(Path(root).glob("sad_incomplete_*.json")))

    def test_short_baseline_and_silent_scene_retry_before_scaling(self):
        with tempfile.TemporaryDirectory() as root:
            bench = sad.SADStreamDensity(root, 10000, "max", 1, 60, 40, root, 5)
            counts = [{"A": 5}, {"A": 2}, {"A": 3}, {"A": 25}, {"A": 1, "B": 2}]
            windows = [({"e2e_latency_count": sum(c.values()), "e2e_latency_max_ms": 500}, c)
                       for c in counts]
            start = datetime(2026, 1, 1, tzinfo=timezone.utc)
            with patch.object(sad, "_docker_compose"), patch.object(sad, "_clean_metrics"), \
                    patch.object(sad, "_wait_for_ovms_ready", return_value=True), \
                    patch.object(sad, "_scale_pipeline_services") as scale, \
                    patch.object(sad, "_wait_for_scenes", side_effect=[
                        {"A"}, {"A"}, {"A"}, {"A", "B"}, {"A", "B"}]), \
                    patch.object(sad, "_collect_latency_from_docker_logs", side_effect=windows), \
                    patch.object(sad, "_collect_latency_from_files",
                                 side_effect=[{"vlm_SAD_avg_ms": 5408, "vlm_pair_count": n}
                                              for n in (0, 1, 1, 1, 1)]), \
                    patch.object(bench, "_memory_safe", return_value=True), \
                    patch.object(sad.time, "sleep"), patch.object(sad.psutil, "cpu_percent", return_value=0), \
                    patch.object(sad, "datetime", wraps=datetime) as clock:
                clock.now.side_effect = [t for seconds in (40, 40, 40, 40, 50)
                                         for t in (start, start + timedelta(seconds=seconds), start)] + [start]
                result = bench.run()
            self.assertEqual([call.args[1] for call in scale.call_args_list], [1, 1, 1, 2, 2])
            self.assertEqual(result.max_scenes, 1)
            self.assertEqual(result.iterations[-1].expected_samples, 8)
            self.assertAlmostEqual(result.iterations[-1].throughput_ratio, 3 / 8)

    def test_incomplete_recovery_requires_two_consecutive_fresh_passes(self):
        with tempfile.TemporaryDirectory() as root:
            bench = sad.SADStreamDensity(root, 10000, "max", 1, 60, 40, root, 6)
            start = datetime(2026, 1, 1, tzinfo=timezone.utc)
            counts = [{"A": 4}] + [{"A": 4}] * 3 + [{"A": 4}] * 4
            pairs = [1, 0, 0, 0, 1, 0, 1, 1]
            with patch.object(sad, "_docker_compose"), patch.object(sad, "_clean_metrics"), \
                    patch.object(sad, "_wait_for_ovms_ready", return_value=True), \
                    patch.object(sad, "_scale_pipeline_services") as scale, \
                    patch.object(sad, "_wait_for_scenes", side_effect=[
                        {"A"}, {"A", "B"}, {"A", "B"}, {"A", "B"},
                        {"A"}, {"A"}, {"A"}, {"A"}]), \
                    patch.object(sad, "_collect_latency_from_docker_logs", side_effect=[
                        ({"e2e_latency_count": 4}, count) for count in counts]), \
                    patch.object(sad, "_collect_latency_from_files", side_effect=[
                        {"vlm_SAD_avg_ms": 7000, "vlm_pair_count": pair} for pair in pairs]), \
                    patch.object(bench, "_memory_safe", return_value=True), \
                    patch.object(sad.time, "sleep"), patch.object(sad.psutil, "cpu_percent", return_value=0), \
                    patch.object(sad, "datetime", wraps=datetime) as clock:
                clock.now.side_effect = [
                    t for _ in range(8)
                    for t in (start, start + timedelta(seconds=40), start)
                ] + [start]
                output = io.StringIO()
                with redirect_stdout(output):
                    result = bench.run()

            text = output.getvalue()
            self.assertEqual([call.args[1] for call in scale.call_args_list],
                             [1, 2, 2, 2, 1, 1, 1, 1])
            self.assertEqual(result.recovery_reason, "incomplete_measurement_retry_limit")
            self.assertEqual(result.max_scenes, 1)
            self.assertEqual(len(result.evidence), 8)
            self.assertEqual(text.count("SWEEPING-START:"), 8)
            self.assertEqual(text.count("SWEEPING-STOP:"), 8)
            self.assertEqual(text.count("Recovery: CONFIRMED"), 1)
            self.assertNotIn("SWEEPING-", text.split("Recovery: CONFIRMED", 1)[1])
            self.assertEqual(result.iterations[0].expected_samples, 4)
            self.assertEqual([window.num_scenes for window in result.iterations], [1, 2])
