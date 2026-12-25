#!/usr/bin/env python3
"""
Stream Density Benchmark - Performance Tools

This file contains ALL benchmark logic including:
- Orchestration
- Latency calculation from metrics
- Pass/fail decisions
- Scaling decisions

POI only provides raw data via files and APIs.

In steady_state with all_cameras, wait for a fresh alert from each scaled
camera under one deadline before stabilisation. Measure for --measure_duration
and exclude events completed during report collection. The default strict
policy requires every previously active camera, including startup-only ones.

Experimental: set POI_CAMERA_02_POLICY=verify_frames before running make
or pass --camera_02_policy verify_frames with steady_state and all_cameras.
Only an unscaled Camera_02 may report no event. Neither VLM nor alerts may
have a measured sample for it, and the alerts snapshot must be available
and complete. A full 500-alert response cannot establish absence of events.

The storewide-lp-broker-1 container must provide mosquitto_sub. At least two
distinct post-inference frames on scenescape/data/camera/Camera_02 must cover
the window with no capture or receipt gap over five seconds, including both
edges. This experimental threshold does not establish matching accuracy.
See camera_02_health in raw/iterNN/latency_samples.json for gap locations.
Only monitor a real measurement window, never a failed readiness attempt.
Verified absence contributes no zero latency. Measured samples still count.
Set POI_CAMERA_02_TAIL_SECONDS=6 with verify_frames to diagnose delayed
delivery. Frames received after the window never repair its coverage or KPI.
"""

import argparse
import calendar
import csv
import json
import logging
import glob
import os
import re
import subprocess
import sys
import time
import psutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, UTC
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Any
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger(__name__)


class CameraReadinessTimeout(TimeoutError):
    def __init__(self, pending: set):
        self.missing = frozenset(pending)
        super().__init__(f"POI startup timeout, missing cameras: {sorted(pending)}")


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark run"""
    target_latency_ms: float = 2000
    latency_metric: str = "avg"  # avg or max
    scene_increment: int = 1
    init_duration: int = 45
    stabilise_duration: int = 30
    max_iterations: int = 50
    max_alert_wait: int = 180
    benchmark_duration: int = 120
    single_run: bool = False
    single_run_scenes: int = 1
    results_dir: str = "./results"
    # steady_state: KPI uses only samples whose frame timestamp is at or after
    # the end of stabilisation; earlier samples are reported separately.
    # startup_inclusive: KPI uses every sample since the iteration started.
    latency_window: str = "steady_state"
    # Seconds to keep collecting after stabilisation (steady_state only).
    measure_duration: int = 120
    # all_cameras: the target must hold for every active camera (worst camera).
    # new_camera: only the camera added by this iteration is evaluated.
    latency_scope: str = "all_cameras"
    # Only VLM samples from this application are POI measurements; other
    # applications' metrics files may sit in the same directories.
    vlm_application: str = "Person-of-Interest"
    camera_02_policy: str = "strict"
    camera_02_tail_seconds: int = 0


STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_INVALID = "INVALID"

# unique_id the POI alert service uses for its all-camera VLM entries.
AGGREGATE_VLM_ID = "person-of-interest"
ALERTS_API_URL = "http://localhost:8000/api/v1/alerts"
ALERTS_API_LIMIT = 200
ALERTS_API_MAX_LIMIT = 500  # POI backend caps GET /api/v1/alerts at 500.


@dataclass
class IterationMetrics:
    """Metrics for one iteration"""
    num_scenes: int
    attempt: int
    recovery_phase: str  # sweep | retry | confirm
    new_component: Optional[str]
    status: str  # PASS | FAIL | INVALID
    status_reason: str
    passed: bool
    latency_ms: Optional[float]
    latency_metric: str
    latency_source: str  # vlm | alerts | none
    latency_scope: str
    latency_camera: Optional[str]
    latency_reason: str
    sample_count: int
    startup_sample_count: int
    startup_sample_count_by_source: Dict[str, int]
    per_camera: Dict[str, Dict[str, Any]]
    memory_percent: float
    cpu_percent: float
    timestamp: str
    alerts: int  # alerts from the new camera (all cameras for baseline)
    alerts_total: int  # alerts from every camera in this iteration
    raw_evidence_dir: Optional[str]
    raw_metrics: Dict[str, Any]  # Raw metrics for debugging


class StreamDensityBenchmark:
    """
    Orchestrates the benchmark - contains ALL decision logic.
    """
    
    def __init__(
        self,
        config: BenchmarkConfig,
        poi_scripts_dir: str,
        app_dir: str,
        resource_config: str = ""
    ):
        self.config = config
        self.poi_scripts_dir = Path(poi_scripts_dir)
        self.app_dir = Path(app_dir)
        self.resource_config = resource_config
        
        # POI script paths (only for actions, NOT for metrics)
        self.scale_script = self.poi_scripts_dir / "benchmark_scale.py"
        self.alert_script = self.poi_scripts_dir / "benchmark_alert.py"
        self.reset_script = self.poi_scripts_dir / "benchmark_reset.py"
        
        # Validate POI scripts exist
        for script in [self.scale_script, self.alert_script, self.reset_script]:
            if not script.exists():
                raise FileNotFoundError(f"POI must provide: {script}")
        
        os.makedirs(config.results_dir, exist_ok=True)
    
    def run(self) -> Dict[str, Any]:
        """Execute benchmark - makes all scaling decisions"""
        monitor = self.config.camera_02_policy == "verify_frames"
        tail = self.config.camera_02_tail_seconds
        if tail < 0 or (tail and not monitor):
            raise ValueError("Camera_02 tail requires verify_frames and a non-negative duration")
        if monitor and (self.config.latency_window != "steady_state"
                        or self.config.latency_scope != "all_cameras"
                        or self.config.measure_duration <= 0):
            raise ValueError("verify_frames requires steady_state, all_cameras and a positive measurement duration")
        self._print_header()
        
        results = {
            "config": asdict(self.config),
            "target_latency_ms": self.config.target_latency_ms,
            "latency_metric": self.config.latency_metric,
            "latency_window": self.config.latency_window,
            "latency_scope": self.config.latency_scope,
            "iterations": [],
            "max_scenes": 0,
            "met_target": False,
            "status": STATUS_FAIL,
            "status_reason": "",
            "best_iteration": None,
            "performance_limit_established": False,
            "limit_reason": None,
            "failed_density": None,
            "recovery": {
                "attempted": False,
                "confirmed": False,
                "reason": None,
                "failed_density": None,
                "recovered_density": None,
            },
            "timestamp": datetime.now().isoformat()
        }
        
        num_scenes = self.config.single_run_scenes if self.config.single_run else 1
        best_metrics = None
        invalid_metrics = None
        max_iterations = 1 if self.config.single_run else self.config.max_iterations
        steady_state = self.config.latency_window == "steady_state"
        active_cameras: set = set()
        phase = "sweep"
        sweep_iterations = 0
        attempt = 0
        # A sweep level can have one retry, and confirmation can visit each
        # previously passing level for at most two windows.
        attempt_budget = max(1, max_iterations * 4)
        passing_densities: List[int] = []
        confirmation_candidates: List[int] = []
        confirmation_passes = 0
        previous_missing = frozenset()
        memory_aborted = False
        recovery_confirmed = False
        unresolved_invalid = False
        terminal_metrics = None

        while attempt < attempt_budget:
            if phase == "sweep":
                if sweep_iterations >= max_iterations:
                    break
                sweep_iterations += 1
            attempt += 1
            iteration = attempt
            # Get new component name for this iteration
            new_component = self._get_new_component_name(num_scenes)
            
            print(f"\n{'='*70}")
            print(f"Iteration {iteration}: Testing {num_scenes} scene(s)")
            if new_component:
                print(f"  New camera: {new_component}")
            print(f"{'='*70}")
            
            # Check memory
            if not self._memory_safe():
                memory_aborted = True
                logger.error("Memory threshold exceeded – stopping")
                break
            
            # Reset POI state
            self._reset_poi_state()
            iteration_start = datetime.now(UTC)
            
            # Scale POI every iteration in stream-density mode.
            # In single-run mode, skip if services are already healthy.
            should_scale = True
            if self.config.single_run and self._is_poi_healthy():
                should_scale = False
                logger.info("Services already healthy - skipping scale in single-run mode")
            if should_scale:
                logger.info("Scaling POI to %d scene(s)...", num_scenes)
                self._scale_poi(num_scenes)
            
            # Wait for alert (tell POI to wait). Stream-density waits already
            # include the stabilisation sleep after the alert.
            readiness_error = None
            missing = frozenset()
            if steady_state and self.config.latency_scope == "all_cameras":
                cameras = self._expected_cameras(num_scenes)
                if len(cameras) != num_scenes:
                    raise RuntimeError(f"Cannot identify all {num_scenes} scaled POI cameras")
                try:
                    self._wait_for_cameras(cameras, datetime.now(UTC))
                    got_alert = True
                    time.sleep(self.config.stabilise_duration)
                except CameraReadinessTimeout as exc:
                    # A readiness timeout is measurement invalidity, not a
                    # target miss. Keep it inside a complete WSF window.
                    got_alert = False
                    missing = exc.missing
                    readiness_error = str(exc)
                    logger.warning("%s at %d scenes: %s", phase, num_scenes, exc)
            elif self.config.single_run:
                got_alert = self._call_alert_script(
                    new_component,
                    self.config.benchmark_duration,
                    iteration_start,
                )
                if got_alert and steady_state:
                    time.sleep(self.config.stabilise_duration)
            else:
                got_alert = self._wait_for_alert_with_retry(
                    new_component, iteration_start
                )
                if not new_component and got_alert:
                    # Keep baseline behavior aligned with legacy implementation.
                    time.sleep(self.config.stabilise_duration)
            
            # Samples whose frame timestamp precedes this mark are start-up
            # samples; only later samples count toward a steady-state KPI.
            steady_start = datetime.now(UTC) if steady_state else None
            print(f"SWEEPING-START: {(steady_start or iteration_start).astimezone().isoformat()}")
            observe_frames = monitor and got_alert and self.config.measure_duration > 0
            with (ThreadPoolExecutor(max_workers=1) if observe_frames else nullcontext()) as pool:
                if pool is not None:
                    frames = pool.submit(_camera_02_frames, self.config.measure_duration + tail)
                if steady_state and got_alert and self.config.measure_duration > 0:
                    logger.info("Collecting steady-state samples for %ds", self.config.measure_duration)
                    time.sleep(self.config.measure_duration)
                measurement_end = datetime.now(UTC)
                raw_metrics = self._collect_raw_metrics(iteration_start, steady_start, measurement_end)
                if pool is not None:
                    observations = frames.result()
                    start_ms = _to_epoch_ms(steady_start)
                    end_ms = _to_epoch_ms(measurement_end)
                    health = _frame_coverage(observations, start_ms, end_ms)
                    if tail:
                        health.update(_late_frame_diagnostics(observations, start_ms, end_ms, tail))
                    raw_metrics["camera_02_health"] = health
            scaled = self._expected_cameras(num_scenes)
            active_cameras.update(scaled)
            active_cameras.update(_cameras_with_samples(raw_metrics))
            if phase == "confirm":
                # Completions during scale-down can reintroduce retired clones.
                # Keep any clone still producing evidence in the KPI window.
                retired = self._expected_cameras(results["failed_density"]) - scaled
                measured = {
                    camera for source in ("vlm", "alerts")
                    for camera, counts in ((raw_metrics.get(source) or {}).get("ids") or {}).items()
                    if counts["measured"]["count"]
                }
                active_cameras.difference_update(retired - measured)
            required = active_cameras.copy()
            if observe_frames and "Camera_02" not in scaled:
                if _verified_no_event(raw_metrics):
                    required.discard("Camera_02")
                else:
                    required.add("Camera_02")
            raw_dir = self._save_raw_evidence(iteration, raw_metrics)

            # Save alert thumbnails for this iteration (best-effort).
            _save_alert_thumbnails(self.config.results_dir, iteration=iteration, since=iteration_start)
            
            # Calculate latency from raw metrics (PURE PERFORMANCE TOOLS LOGIC)
            selection = self._calculate_latency_from_metrics(
                raw_metrics, 
                component_filter=new_component,
                metric_type=self.config.latency_metric,
                scope=self.config.latency_scope,
                required_cameras=required,
            )
            status, status_reason = _determine_status(
                selection, got_alert, new_component, self.config.target_latency_ms
            )
            if readiness_error:
                status = STATUS_INVALID
                status_reason = readiness_error
            
            metrics = IterationMetrics(
                num_scenes=num_scenes,
                attempt=attempt,
                recovery_phase=phase,
                new_component=new_component or "baseline",
                status=status,
                status_reason=status_reason,
                passed=status == STATUS_PASS,
                latency_ms=selection["latency_ms"],
                latency_metric=self.config.latency_metric,
                latency_source=selection["source"],
                latency_scope=selection["scope"],
                latency_camera=selection["camera"],
                latency_reason=selection["reason"],
                sample_count=selection["sample_count"],
                startup_sample_count=selection["startup_sample_count"],
                startup_sample_count_by_source=selection["startup_sample_count_by_source"],
                per_camera=selection["per_camera"],
                memory_percent=psutil.virtual_memory().percent,
                cpu_percent=psutil.cpu_percent(interval=1),
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                alerts=self._extract_alert_count(raw_metrics, new_component),
                alerts_total=self._extract_total_alert_count(raw_metrics),
                raw_evidence_dir=raw_dir,
                raw_metrics=raw_metrics,
            )
            print(f"  {'✓' if metrics.passed else '✗'} {status} - {status_reason}")
            
            # Store iteration
            self._print_iteration(metrics)
            print(f"SWEEPING-STOP: {measurement_end.astimezone().isoformat()}")
            results["iterations"].append(asdict(metrics))
            terminal_metrics = metrics
            
            # Track best iteration
            if metrics.passed and (
                not best_metrics or metrics.num_scenes > best_metrics.num_scenes
            ):
                best_metrics = metrics

            if status == STATUS_INVALID and not _is_recoverable_invalid(status_reason):
                invalid_metrics = metrics
                logger.error("Non-recoverable INVALID (%s) – stopping", status_reason)
                break

            if phase == "retry":
                if status != STATUS_INVALID:
                    # Resolve the parser's INVALID state before another
                    # window, including when this complete retry is a valid
                    # target miss.
                    print("Recovery: RETRY")
                    invalid_metrics = None
                    unresolved_invalid = False
                    if status == STATUS_PASS:
                        if num_scenes not in passing_densities:
                            passing_densities.append(num_scenes)
                        phase = "sweep"
                        num_scenes += self.config.scene_increment
                        continue
                    logger.info("Retry at %d was a valid target miss", num_scenes)
                    results["limit_reason"] = status_reason
                    results["failed_density"] = num_scenes
                    break

                # The one same-level retry was also invalid. Confirm the last
                # lower passing density, then walk down through earlier passes.
                confirmation_candidates = sorted(
                    (n for n in passing_densities if n < num_scenes), reverse=True
                )
                if not confirmation_candidates:
                    invalid_metrics = metrics
                    break
                phase = "confirm"
                num_scenes = confirmation_candidates.pop(0)
                confirmation_passes = 0
                continue

            if phase == "confirm":
                if status == STATUS_PASS:
                    previous_missing = frozenset()
                    confirmation_passes += 1
                    if confirmation_passes == 2:
                        recovery_confirmed = True
                        invalid_metrics = None
                        unresolved_invalid = False
                        break
                    continue

                # Confirmation must be two consecutive complete PASS windows.
                # A missing sample or valid target miss steps down rather than
                # being reclassified as a performance limit.
                confirmation_passes = 0
                if not confirmation_candidates:
                    break
                # A disappearing clone may not be required at the next density.
                persistent = previous_missing & missing
                if persistent:
                    persistent &= self._expected_cameras(confirmation_candidates[0])
                if persistent:
                    invalid_metrics = metrics
                    results["limit_reason"] = (
                        f"persistent camera readiness timeout: {sorted(persistent)}"
                    )
                    results["recovery"]["reason"] = results["limit_reason"]
                    logger.error("%s; stopping recovery", results["limit_reason"])
                    break
                previous_missing = missing
                num_scenes = confirmation_candidates.pop(0)
                continue

            # Normal sweep decision.
            if status == STATUS_INVALID:
                invalid_metrics = metrics
                if not passing_densities:
                    # Never mask an invalid baseline/infrastructure start.
                    logger.error("Baseline INVALID (%s) – stopping", status_reason)
                    break
                results["recovery"].update({
                    "attempted": True,
                    "reason": status_reason,
                    "failed_density": num_scenes,
                })
                results["limit_reason"] = status_reason
                results["failed_density"] = num_scenes
                unresolved_invalid = True
                phase = "retry"
                continue
            if not metrics.passed:
                logger.info("Iteration %d failed (%s) – stopping", iteration, status_reason)
                if best_metrics:
                    results["performance_limit_established"] = not results["recovery"]["attempted"]
                    results["limit_reason"] = status_reason
                    results["failed_density"] = num_scenes
                break

            if num_scenes not in passing_densities:
                passing_densities.append(num_scenes)
            num_scenes += self.config.scene_increment

        if attempt >= attempt_budget and unresolved_invalid:
            results["limit_reason"] = "recovery attempt budget exhausted"
            results["recovery"]["reason"] = results["limit_reason"]
        
        # Finalize results. Missing measurements make the whole run INVALID:
        # it never reports PASS, even if earlier densities passed.
        if best_metrics:
            results["max_scenes"] = best_metrics.num_scenes
            results["best_iteration"] = asdict(best_metrics)
        if memory_aborted:
            results["status"] = STATUS_INVALID
            results["status_reason"] = f"memory threshold exceeded before {num_scenes} scene(s)"
        elif recovery_confirmed:
            # A previously passing but now unconfirmed higher level is not the
            # recovered maximum.
            best_metrics = terminal_metrics
            results["max_scenes"] = num_scenes
            results["best_iteration"] = asdict(terminal_metrics)
            results["status"] = STATUS_PASS
            results["met_target"] = True
            results["performance_limit_established"] = False
            results["status_reason"] = (
                f"recovery confirmed at {num_scenes} scene(s) after invalid "
                f"{results['failed_density']} scene(s): {results['limit_reason']}"
            )
            results["recovery"].update({
                "confirmed": True,
                "recovered_density": num_scenes,
            })
            # This is deliberately the final recovery marker: no measurement
            # window may follow it.
            print("Recovery: CONFIRMED")
        elif invalid_metrics:
            results["status"] = STATUS_INVALID
            results["status_reason"] = (
                f"{invalid_metrics.num_scenes} scene(s): {invalid_metrics.status_reason}"
            )
        elif best_metrics:
            results["status"] = STATUS_PASS
            results["met_target"] = True
            results["status_reason"] = f"max {best_metrics.num_scenes} scene(s) met the target"
        else:
            results["status_reason"] = "no iteration met the target"
        
        self._export_results(results)
        self._print_summary(results)
        
        return results
    
    # ========================================================================
    # LATENCY CALCULATION LOGIC (Moved from POI to Performance Tools)
    # ========================================================================
    
    def _collect_raw_metrics(
        self, since: datetime, steady_start: Optional[datetime], end: datetime
    ) -> Dict[str, Any]:
        """
        Collect raw metrics from POI's metrics files and API.
        
        POI writes:
        - <results_dir>/vlm_application_metrics_*.txt (VLM metrics)
        - Provides /api/v1/alerts endpoint
        
        Samples completed after *since* belong to this iteration. With a
        *steady_start*, samples whose frame timestamp precedes it are kept
        apart as start-up samples and excluded from the KPI.
        """
        since_ms = _to_epoch_ms(since)
        steady_ms = _to_epoch_ms(steady_start) if steady_start else None
        end_ms = _to_epoch_ms(end)
        raw_metrics: Dict[str, Any] = {
            "window": {
                "mode": self.config.latency_window,
                "iteration_start_ms": since_ms,
                "steady_start_ms": steady_ms,
                "measurement_end_ms": end_ms,
                "collected_at_ms": _to_epoch_ms(datetime.now(UTC)),
            },
        }
        
        # Read VLM metrics files (written by POI's alert_service.py)
        raw_metrics['vlm'] = self._read_vlm_metrics_files(since_ms, steady_ms, end_ms)
        
        # Read alerts API (provided by POI)
        limit = (ALERTS_API_MAX_LIMIT if self.config.camera_02_policy == "verify_frames"
                 else ALERTS_API_LIMIT)
        alerts_payload = _fetch_alerts_api(limit=limit)
        raw_metrics['alerts'] = _summarise_alerts(alerts_payload, since_ms, steady_ms, end_ms, limit=limit)
        raw_metrics['_alerts_payload'] = alerts_payload
        
        return raw_metrics
    
    def _read_vlm_metrics_files(
        self, since_ms: int, steady_ms: Optional[int] = None, end_ms: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Parse VLM application metrics files.

        Uses a pure-Python implementation so no pandas/numpy is required.
        The files contain start/end event lines like:
          application=Person-of-Interest id=Camera_01-3 event=start timestamp_ms=1234567890
          application=Person-of-Interest id=Camera_01-3 event=end   timestamp_ms=1234568000
        """
        files: List[str] = []
        samples: List[Dict[str, Any]] = []
        seen = set()
        for d in (self.config.results_dir, "/tmp"):
            if not os.path.isdir(d):
                continue
            for path in _find_vlm_metrics_files(d):
                files.append(path)
                try:
                    pairs = _parse_vlm_metrics_file(path)
                except OSError as e:
                    logger.warning("Failed to read VLM metrics %s: %s", path, e)
                    continue
                app = self.config.vlm_application
                for sample in pairs:
                    if app and sample.get("application") != app:
                        continue
                    key = (sample["id"], sample["start_ms"], sample["end_ms"])
                    if key not in seen:
                        seen.add(key)
                        samples.append(sample)

        result = _bucket_samples(samples, since_ms, steady_ms, end_ms)
        result["files"] = files
        if not result["ids"]:
            logger.warning("No VLM metrics samples in this iteration's window")
        return result
    
    def _calculate_latency_from_metrics(
        self, 
        raw_metrics: Dict[str, Any], 
        component_filter: Optional[str] = None,
        metric_type: str = "avg",
        scope: str = "new_camera",
        required_cameras: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """
        Select the KPI latency from raw metrics, honouring *metric_type*.

        VLM metrics are the primary source. The alerts API is used only when
        the VLM source has no samples in the window, and the selection
        records which source was used and why. Camera ids match exactly.
        In all_cameras scope every camera in *required_cameras* (cameras
        measured in earlier iterations) must have samples.

        Returns a dict with latency_ms (None when nothing valid exists),
        source, scope, camera, sample_count, startup_sample_count,
        per_camera and reason.
        """
        fallback_reason = ""
        startup_by_source = {
            source: _startup_total(raw_metrics.get(source) or {})
            for source in ("vlm", "alerts")
        }
        for source in ("vlm", "alerts"):
            data = raw_metrics.get(source) or {}
            selection = _select_from_source(
                source, data, component_filter, metric_type, scope, required_cameras
            )
            if selection is not None:
                selection["startup_sample_count_by_source"] = startup_by_source
                if fallback_reason:
                    selection["reason"] = f"{fallback_reason}; {selection['reason']}"
                logger.info(
                    "Latency %s=%s from %s (%s)", metric_type,
                    _fmt_ms(selection["latency_ms"]), source, selection["reason"],
                )
                return selection
            if source == "vlm":
                fallback_reason = "VLM metrics have no samples in window, fell back to alerts API"
                logger.warning(fallback_reason)
        
        logger.warning("No valid latency metrics found")
        # Keep whatever start-up evidence exists, from the primary source
        # that has any, so a start-up-only iteration is not reported empty.
        evidence = next(
            (s for s in ("vlm", "alerts") if startup_by_source[s]), "vlm"
        )
        reason = "no VLM or alerts samples in KPI window"
        if any(startup_by_source.values()):
            reason += (
                f" (start-up samples only: vlm={startup_by_source['vlm']}, "
                f"alerts={startup_by_source['alerts']})"
            )
        return {
            "latency_ms": None, "source": "none", "scope": scope,
            "camera": None, "sample_count": 0,
            "startup_sample_count": startup_by_source[evidence],
            "startup_sample_count_by_source": startup_by_source,
            "per_camera": _per_camera(
                raw_metrics.get(evidence) or {}, f"{metric_type}_ms"
            ),
            "reason": reason,
        }
    
    def _extract_alert_count(self, raw_metrics: Dict[str, Any], component_filter: Optional[str]) -> int:
        """Alerts from *component_filter* (all cameras when None) this iteration."""
        alerts_data = raw_metrics.get('alerts', {})
        if component_filter:
            return alerts_data.get("alerts_by_camera", {}).get(component_filter, 0)
        return alerts_data.get('total_alerts', 0)
    
    def _extract_total_alert_count(self, raw_metrics: Dict[str, Any]) -> int:
        """Alerts from every camera this iteration.

        This is an alert count, not a frame/inference detection counter.
        """
        return raw_metrics.get('alerts', {}).get('total_alerts', 0)
    
    def _save_raw_evidence(self, iteration: int, raw_metrics: Dict[str, Any]) -> Optional[str]:
        """Persist the raw application data behind this iteration's KPI.

        Writes the alerts API response, every parsed latency sample, and a
        copy of VLM metrics files that live outside results_dir. File names
        avoid the consolidator's KPI patterns ("camera",
        "vlm_application_metrics") so they are never parsed as KPIs.
        """
        import shutil
        payload = raw_metrics.pop('_alerts_payload', None)
        raw_dir = os.path.join(self.config.results_dir, "raw", f"iter{iteration:02d}")
        try:
            os.makedirs(raw_dir, exist_ok=True)
            with open(os.path.join(raw_dir, "alerts_api.json"), "w") as fh:
                json.dump(payload, fh, indent=2)
            with open(os.path.join(raw_dir, "latency_samples.json"), "w") as fh:
                json.dump({
                    "window": raw_metrics.get("window"),
                    **({"camera_02_health": raw_metrics["camera_02_health"]}
                       if "camera_02_health" in raw_metrics else {}),
                    "vlm": raw_metrics.get("vlm", {}).get("samples"),
                    "alerts": raw_metrics.get("alerts", {}).get("samples"),
                }, fh, indent=2)
            results_root = os.path.realpath(self.config.results_dir)
            for i, path in enumerate(raw_metrics.get("vlm", {}).get("files", [])):
                if not os.path.realpath(path).startswith(results_root + os.sep):
                    shutil.copy2(path, os.path.join(raw_dir, f"vlm_events_{i:02d}.log"))
        except OSError as e:
            logger.warning("Could not save raw evidence to %s: %s", raw_dir, e)
            return None
        return raw_dir
    
    # ========================================================================
    # POI Action Delegation (only for actions, NOT for metrics)
    # ========================================================================
    
    def _scale_poi(self, num_scenes: int) -> None:
        """Tell POI to scale to N scenes"""
        result = subprocess.run(
            [
                sys.executable, str(self.scale_script),
                "--app_dir", str(self.app_dir),
                "--num_scenes", str(num_scenes),
                "--resource_config", self.resource_config
            ],
            capture_output=True, text=True
        )
        
        if result.returncode != 0:
            logger.error("Scale script failed: %s", result.stderr)
            raise RuntimeError(f"Scale failed: {result.stderr}")
        
        logger.info("POI scaled to %d scenes", num_scenes)
    
    def _expected_cameras(self, num_scenes: int) -> set:
        """Scaled cameras running at *num_scenes*: the base camera and its clones.

        POI scales by cloning one base camera (``<base>-3``, ``<base>-4``,
        ...), named by ``benchmark_scale.py --get_new_component``. Other
        configured cameras are not scaled and are only required once they
        produce samples, because their video may contain no person of
        interest at all.
        """
        cache = self.__dict__.setdefault("_component_names", {})

        def name_for(n: int) -> Optional[str]:
            if n not in cache:
                cache[n] = self._get_new_component_name(n)
            return cache[n]

        clones = {
            name for n in range(2, num_scenes + 1) if (name := name_for(n))
        }
        first_clone = name_for(2)
        if first_clone and "-" in first_clone:
            clones.add(first_clone.rsplit("-", 1)[0])
        return clones

    def _get_new_component_name(self, num_scenes: int) -> Optional[str]:
        """Ask POI what component was added"""
        result = subprocess.run(
            [
                sys.executable, str(self.scale_script),
                "--app_dir", str(self.app_dir),
                "--get_new_component", str(num_scenes)
            ],
            capture_output=True, text=True
        )
        
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        return None
    
    def _wait_for_cameras(self, cameras: set, since: datetime) -> None:
        """Require fresh alerts from all scaled cameras under a shared deadline."""
        pending = cameras.copy()
        since_ms = _to_epoch_ms(since)
        timeout = (self.config.benchmark_duration if self.config.single_run
                   else self.config.max_alert_wait)
        deadline = time.monotonic() + timeout
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CameraReadinessTimeout(pending)
            alerts = _summarise_alerts(_fetch_alerts_api(), since_ms, since_ms)
            pending.difference_update(s["id"] for s in alerts["samples"]
                                      if s["window"] == "measured" and s["latency_ms"] > 0)
            if pending:
                time.sleep(min(3, remaining))

    def _wait_for_alert_with_retry(
        self, component_name: Optional[str], iteration_start: datetime
    ) -> bool:
        """Tell POI to wait for alert"""
        if not component_name:
            return self._call_alert_script(None, self.config.init_duration, iteration_start)
        
        total_waited = 0
        while total_waited < self.config.max_alert_wait:
            window = min(self.config.init_duration, 
                        self.config.max_alert_wait - total_waited)
            
            got_alert = self._call_alert_script(component_name, window, iteration_start)
            
            if got_alert:
                logger.info("Alert received from %s", component_name)
                time.sleep(self.config.stabilise_duration)
                return True
            
            total_waited += window
            logger.info("No alert yet (%ds/%ds) - retrying", total_waited, self.config.max_alert_wait)
        
        return False
    
    def _call_alert_script(
        self, component_name: Optional[str], timeout: int, since: datetime
    ) -> bool:
        """Call POI's alert waiting script"""
        cmd = [
            sys.executable, str(self.alert_script),
            "--app_dir", str(self.app_dir),
            "--timeout", str(timeout),
            "--since", since.isoformat()
        ]
        if component_name:
            cmd.extend(["--component", component_name])
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        return result.returncode == 0
    
    def _reset_poi_state(self) -> None:
        """Tell POI to reset state"""
        subprocess.run(
            [sys.executable, str(self.reset_script), "--app_dir", str(self.app_dir)],
            capture_output=True
        )
    
    def _is_poi_healthy(self) -> bool:
        """Check if POI services are already running"""
        result = subprocess.run(
            [sys.executable, str(self.scale_script), "--app_dir", str(self.app_dir), "--check_healthy"],
            capture_output=True, text=True
        )
        return result.returncode == 0
    
    # ========================================================================
    # Decision Logic (in performance-tools)
    # ========================================================================
    
    def _memory_safe(self) -> bool:
        """DECISION: Is memory usage safe?"""
        mem = psutil.virtual_memory()
        if mem.percent > 90:
            logger.warning("Memory at %.1f%% (threshold 90%%)", mem.percent)
            return False
        return True
    
    # ========================================================================
    # Output Methods
    # ========================================================================
    
    def _print_header(self):
        print("=" * 70)
        print("Stream Density Benchmark - Performance Tools")
        print("(Performance Tools handles ALL metrics & decisions)")
        print("=" * 70)
        print(f"  Target Latency:    {self.config.target_latency_ms:.0f}ms")
        print(f"  Latency Metric:    {self.config.latency_metric}")
        print(f"  Scene Increment:   +{self.config.scene_increment}")
        print(f"  Results Dir:       {self.config.results_dir}")
        print("=" * 70)
    
    def _print_iteration(self, metrics: IterationMetrics):
        print(f"\n  Scenes:      {metrics.num_scenes}")
        if metrics.new_component != "baseline":
            print(f"  New Camera:  {metrics.new_component}")
        print(f"  Status:      {metrics.status} ({metrics.status_reason})")
        print(f"  Latency:     {_fmt_ms(metrics.latency_ms)} "
              f"[{metrics.latency_metric}, {metrics.latency_source}, {metrics.latency_scope}]")
        print(f"  Source:      {metrics.latency_reason}")
        print(f"  Samples:     {metrics.sample_count} "
              f"(start-up excluded: {metrics.startup_sample_count})")
        for cam, info in sorted(metrics.per_camera.items()):
            print(f"    {cam:<16} n={info['count']:<4} "
                  f"start-up={info['startup_count']:<4} {_fmt_ms(info['value_ms'])}")
        print(f"  Alerts:      {metrics.alerts} (all cameras: {metrics.alerts_total})")
        print(f"  Memory:      {metrics.memory_percent:.1f}%")
        print(f"  CPU:         {metrics.cpu_percent:.1f}%")
        if metrics.raw_evidence_dir:
            print(f"  Raw data:    {metrics.raw_evidence_dir}")
    
    def _print_summary(self, results: Dict):
        print("\n" + "=" * 70)
        print("BENCHMARK RESULTS")
        print("=" * 70)
        print(f"  Status:          {results['status']} ({results['status_reason']})")
        print(f"  Target Latency:  {self.config.target_latency_ms:.0f}ms "
              f"({self.config.latency_metric}, {self.config.latency_window}, "
              f"{self.config.latency_scope})")
        print(f"  Max Scenes:      {results['max_scenes']}")
        print(f"  Met Target:      {'Yes' if results['met_target'] else 'No'}")
        print("=" * 70)

        iterations = results.get("iterations", [])
        if not iterations:
            return

        print()
        print(
            f"{'Scenes':<8}"
            f"{'Camera':<16}"
            f"{'Latency':<12}"
            f"{'Source':<8}"
            f"{'Samples':<9}"
            f"{'Alerts':<8}"
            f"{'Mem %':<8}"
            f"{'CPU %':<8}"
            f"{'Status':<8}"
        )
        print("-" * 85)
        for it in iterations:
            camera = it.get("new_component") or "baseline"
            print(
                f"{it.get('num_scenes', 0):<8}"
                f"{camera:<16}"
                f"{_fmt_ms(it.get('latency_ms')):<12}"
                f"{it.get('latency_source', ''):<8}"
                f"{it.get('sample_count', 0):<9}"
                f"{it.get('alerts', 0):<8}"
                f"{it.get('memory_percent', 0):<8.1f}"
                f"{it.get('cpu_percent', 0):<8.1f}"
                f"{it.get('status', ''):<8}"
            )
        print("=" * 85)
    
    def _export_results(self, results: Dict):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        json_path = os.path.join(self.config.results_dir, f"poi_stream_density_{timestamp}.json")
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nJSON results: {json_path}")
        
        csv_path = os.path.join(self.config.results_dir, f"poi_stream_density_{timestamp}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "scenes", "component", "status", "latency_ms", "latency_metric",
                "latency_source", "latency_scope", "latency_camera", "sample_count",
                "startup_sample_count", "alerts", "alerts_total", "passed",
            ])
            for it in results['iterations']:
                latency = it['latency_ms']
                writer.writerow([
                    it['num_scenes'], it['new_component'], it['status'],
                    "" if latency is None else f"{latency:.0f}",
                    it['latency_metric'], it['latency_source'], it['latency_scope'],
                    it['latency_camera'] or "", it['sample_count'],
                    it['startup_sample_count'], it['alerts'], it['alerts_total'],
                    it['passed'],
                ])
        print(f"CSV results: {csv_path}")


def _save_alert_thumbnails(results_dir: str, iteration: int = 1,
                           since: Optional[datetime] = None) -> int:
    """Fetch alert thumbnails from POI API and save under results_dir.

    Returns the number of thumbnails saved.
    """
    import urllib.error
    import urllib.request
    from datetime import datetime as _dt, timezone as _tz

    thumbs_dir = os.path.join(results_dir, f"thumbnails_iter{iteration}")
    try:
        os.makedirs(thumbs_dir, exist_ok=True)
    except PermissionError:
        logger.warning(
            "Cannot create thumbnails directory %s (permission denied)",
            thumbs_dir,
        )
        return 0

    try:
        req = urllib.request.Request("http://localhost:8000/api/v1/alerts")
        with urllib.request.urlopen(req, timeout=10) as resp:
            alerts = json.loads(resp.read().decode())
    except Exception as e:
        logger.warning("Failed to fetch alerts for thumbnails: %s", e)
        return 0

    if not isinstance(alerts, list) or not alerts:
        return 0

    saved = 0
    for i, alert in enumerate(alerts):
        if since is not None:
            dispatched_str = alert.get("dispatched_at", "")
            if dispatched_str:
                try:
                    dispatched = _dt.fromisoformat(dispatched_str.replace("Z", "+00:00"))
                    since_aware = since.astimezone(_tz.utc) if since.tzinfo else since.replace(tzinfo=_tz.utc)
                    dispatched_aware = dispatched.astimezone(_tz.utc) if dispatched.tzinfo else dispatched.replace(tzinfo=_tz.utc)
                    if dispatched_aware < since_aware:
                        continue
                except (ValueError, TypeError):
                    pass

        match_data = alert.get("match", {})
        thumb_url = match_data.get("thumbnail_path") or alert.get("thumbnail_path") or ""
        object_id = alert.get("object_id", "")
        poi_id = alert.get("poi_id", "unknown")
        camera_id = match_data.get("camera_id") or alert.get("camera_id", "unknown")

        if thumb_url.startswith("/"):
            thumb_url = f"http://localhost:8000{thumb_url}"
        elif not thumb_url and object_id:
            thumb_url = f"http://localhost:8000/api/v1/thumbnail/{object_id}"
        else:
            continue

        try:
            req = urllib.request.Request(thumb_url)
            with urllib.request.urlopen(req, timeout=10) as resp:
                img_data = resp.read()

            safe_cam = re.sub(r"[^a-zA-Z0-9_-]", "_", camera_id)
            safe_poi = re.sub(r"[^a-zA-Z0-9_-]", "_", poi_id)
            out_name = f"alert_{i:03d}_{safe_poi}_{safe_cam}.jpg"
            out_path = os.path.join(thumbs_dir, out_name)
            with open(out_path, "wb") as fh:
                fh.write(img_data)
            saved += 1
        except urllib.error.HTTPError as e:
            logger.debug("Thumbnail HTTP %d for %s", e.code, thumb_url)
        except Exception as e:
            logger.debug("Thumbnail save failed for %s: %s", thumb_url, e)

    if saved:
        logger.info("Saved %d alert thumbnails to %s", saved, thumbs_dir)
    return saved
    

# ---------------------------------------------------------------------------
# Pure-Python metrics parsing and KPI selection (no pandas/numpy dependency)
# ---------------------------------------------------------------------------

_KV_PATTERN = re.compile(r'(\w+)=([^\s]+)')


def _to_epoch_ms(dt: datetime) -> int:
    """Epoch milliseconds for *dt*; naive datetimes are treated as UTC."""
    if dt.tzinfo is None:
        return int(calendar.timegm(dt.timetuple()) * 1000 + dt.microsecond // 1000)
    return int(dt.timestamp() * 1000)


def _fmt_ms(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.0f}ms"


def _find_vlm_metrics_files(results_dir: str) -> List[str]:
    """Every vlm_application_metrics*.txt under *results_dir*, oldest first."""
    return [
        str(p) for p in sorted(
            Path(results_dir).rglob("vlm_application_metrics*.txt"),
            key=lambda p: p.stat().st_mtime,
        )
    ]


def _parse_vlm_metrics_file(path: str) -> List[Dict[str, Any]]:
    """Pair start/end events of one VLM metrics file into latency samples.

    Parses lines of the form:
      application=<name> id=<id> event=start|end timestamp_ms=<epoch_ms>

    Pairing follows file order per (application, id): the POI writes a start
    line (frame timestamp) just before its end line, so an end closes the
    most recent open start. Pairs are built before any time filtering, so a
    start whose frame timestamp predates the window still pairs with its end.
    """
    open_starts: Dict[tuple, List[int]] = {}
    samples: List[Dict[str, Any]] = []
    with open(path) as fh:
        for line in fh:
            if "application=" not in line or "timestamp_ms=" not in line:
                continue
            data = dict(_KV_PATTERN.findall(line))
            app = data.get("application", "")
            id_ = data.get("id", "")
            event = data.get("event", "")
            try:
                ts = int(data.get("timestamp_ms", ""))
            except ValueError:
                continue
            if not (app and id_ and event in ("start", "end")):
                continue
            stack = open_starts.setdefault((app, id_), [])
            if event == "start":
                stack.append(ts)
            elif stack:
                start = stack.pop()
                samples.append({
                    "application": app, "id": id_, "start_ms": start,
                    "end_ms": ts, "latency_ms": float(ts - start),
                })
    return samples


def _latency_stats(values: List[float]) -> Dict[str, Any]:
    """count/avg/max/min/p50/p95 (nearest-rank) of *values*."""
    if not values:
        return {"count": 0}
    ordered = sorted(values)

    def pct(p: float) -> float:
        rank = max(1, -(-len(ordered) * p // 100))
        return ordered[int(rank) - 1]

    return {
        "count": len(ordered),
        "avg_ms": sum(ordered) / len(ordered),
        "max_ms": ordered[-1],
        "min_ms": ordered[0],
        "p50_ms": pct(50),
        "p95_ms": pct(95),
    }


def _bucket_samples(
    samples: List[Dict[str, Any]], since_ms: int, steady_ms: Optional[int],
    end_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Split this iteration's samples into KPI-window and start-up buckets.

    A sample belongs to the iteration when it completed at or after
    *since_ms*. With *steady_ms*, samples whose start (frame timestamp) is
    earlier are start-up samples, reported but excluded from the KPI.
    """
    measured: Dict[str, List[float]] = {}
    startup: Dict[str, List[float]] = {}
    kept: List[Dict[str, Any]] = []
    for sample in samples:
        if end_ms is not None and sample["end_ms"] >= end_ms:
            continue
        if sample["end_ms"] < since_ms or sample["latency_ms"] < 0:
            continue
        is_startup = steady_ms is not None and sample["start_ms"] < steady_ms
        bucket = startup if is_startup else measured
        bucket.setdefault(sample["id"], []).append(sample["latency_ms"])
        kept.append({**sample, "window": "startup" if is_startup else "measured"})
    ids = {
        id_: {
            "measured": _latency_stats(measured.get(id_, [])),
            "startup": _latency_stats(startup.get(id_, [])),
        }
        for id_ in sorted(set(measured) | set(startup))
    }
    return {"ids": ids, "samples": kept}


def _fetch_alerts_api(url: str = ALERTS_API_URL, limit: int = ALERTS_API_LIMIT) -> Optional[list]:
    """Raw alerts list from the POI API, or None when unavailable."""
    import urllib.request
    try:
        req = urllib.request.Request(f"{url}?limit={limit}")
        with urllib.request.urlopen(req, timeout=10) as resp:
            alerts = json.loads(resp.read().decode())
    except Exception as e:
        logger.warning("Failed to fetch alerts: %s", e)
        return None
    if not isinstance(alerts, list):
        logger.warning("Unexpected alerts API payload: %s", type(alerts).__name__)
        return None
    if len(alerts) >= limit:
        logger.warning("Alerts API returned the %d-alert limit; older alerts may be missing", limit)
    return alerts


def _summarise_alerts(
    alerts: Optional[list], since_ms: int, steady_ms: Optional[int],
    end_ms: Optional[int] = None, *, limit: int = ALERTS_API_LIMIT,
) -> Dict[str, Any]:
    """Alert counts and latency samples (dispatched_at - frame timestamp).

    Alert format:
    {
        "timestamp": "2024-01-01T12:00:00.123Z",  # Frame capture time
        "dispatched_at": "2024-01-01T12:00:00.456Z",  # Alert dispatch time
        "match": {"camera_id": "Camera_01-3"}
    }
    """
    if alerts is None:
        return {"available": False, "total_alerts": 0, "alerts_by_camera": {},
                "ids": {}, "samples": []}

    def parse_ms(value: str) -> int:
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return _to_epoch_ms(dt)

    samples: List[Dict[str, Any]] = []
    incomplete_camera_02 = False
    for alert in alerts:
        camera_id = (alert.get("match") or {}).get("camera_id") or alert.get("camera_id", "unknown")
        frame_ts = alert.get("timestamp", "")
        dispatched_ts = alert.get("dispatched_at", "")
        if not frame_ts or not dispatched_ts:
            incomplete_camera_02 |= camera_id == "Camera_02"
            continue
        try:
            start, end = parse_ms(frame_ts), parse_ms(dispatched_ts)
        except (ValueError, TypeError) as e:
            incomplete_camera_02 |= camera_id == "Camera_02"
            logger.debug("Failed to parse alert timestamps: %s", e)
            continue
        if camera_id == "Camera_02" and end < start:
            incomplete_camera_02 = True
        samples.append({"id": camera_id, "start_ms": start, "end_ms": end,
                        "latency_ms": float(end - start)})

    result = _bucket_samples(samples, since_ms, steady_ms, end_ms)
    if incomplete_camera_02:
        result["incomplete_camera_02"] = True
    by_camera: Dict[str, int] = {}
    for sample in result["samples"]:
        by_camera[sample["id"]] = by_camera.get(sample["id"], 0) + 1
    result.update({
        "available": True,
        "total_alerts": len(result["samples"]),
        "alerts_by_camera": by_camera,
        "truncated": len(alerts) >= limit,
    })
    return result


def _startup_total(data: Dict[str, Any]) -> int:
    """Start-up samples across every id of one source."""
    return sum(v["startup"]["count"] for v in (data.get("ids") or {}).values())


def _per_camera(data: Dict[str, Any], key: str) -> Dict[str, Dict[str, Any]]:
    """KPI and start-up counts per camera; value_ms is None without KPI samples."""
    return {
        cam: {
            "count": v["measured"]["count"],
            "startup_count": v["startup"]["count"],
            "value_ms": v["measured"][key] if v["measured"]["count"] else None,
        }
        for cam, v in (data.get("ids") or {}).items()
        if cam != AGGREGATE_VLM_ID
    }


def _camera_02_frames(duration: int) -> List[tuple]:
    """Keep only capture and receipt times, never MQTT payloads or images."""
    cmd = ["timeout", str(duration + 4), "docker", "exec", "storewide-lp-broker-1",
           "mosquitto_sub", "--quiet", "-R", "-W", str(duration), "-t", "scenescape/data/camera/Camera_02"]
    frames = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:
        for line in process.stdout:
            received = _to_epoch_ms(datetime.now(UTC))
            try:
                data = json.loads(line)
                if not isinstance(data, dict) or data.get("id") != "Camera_02":
                    continue
                timestamp = data.get("timestamp")
                if not isinstance(timestamp, str):
                    continue
                captured = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            except ValueError:
                continue
            if captured.tzinfo is not None:
                frames.append((_to_epoch_ms(captured), received))
    # mosquitto_sub returns MOSQ_ERR_TIMEOUT when its -W deadline expires.
    if process.returncode not in (0, 27):
        logger.error("Camera_02 MQTT monitor exited with status %s", process.returncode)
        return []
    return frames


def _late_frame_diagnostics(frames: List[tuple], start: int, end: int, seconds: int) -> Dict[str, Any]:
    on_time = {ts for ts, received in frames if start <= ts <= received < end}
    late = {ts for ts, received in frames if start <= ts < end <= received < end + seconds * 1000}
    late -= on_time
    return {"tail_seconds": seconds, "late_frames": len(late),
            "last_late_capture_before_end_ms": end - max(late) if late else None}


def _frame_coverage(frames: List[tuple], start: int, end: int) -> Dict[str, Any]:
    last = last_received = start
    count = 0
    capture_gap = receipt_gap = 0
    capture_at = receipt_at = "empty"
    for captured, received in frames:
        if not start <= captured <= received < end or (count and captured <= last):
            continue
        if captured - last > capture_gap:
            capture_gap = captured - last
            capture_at = "internal" if count else "leading"
        if received - last_received > receipt_gap:
            receipt_gap = received - last_received
            receipt_at = "internal" if count else "leading"
        count += 1
        last = captured
        last_received = received
    if end - last > capture_gap:
        capture_gap = end - last
        capture_at = "trailing" if count else "empty"
    if end - last_received > receipt_gap:
        receipt_gap = end - last_received
        receipt_at = "trailing" if count else "empty"
    max_gap = max(capture_gap, receipt_gap)
    return {"frames": count, "max_gap_ms": max_gap, "verified": count >= 2 and max_gap <= 5000,
            "capture_gap_ms": capture_gap, "capture_gap_at": capture_at,
            "receipt_gap_ms": receipt_gap, "receipt_gap_at": receipt_at}


def _verified_no_event(raw: Dict[str, Any]) -> bool:
    health = raw["camera_02_health"]
    alerts = raw["alerts"]
    measured = any(source.get("ids", {}).get("Camera_02", {}).get("measured", {}).get("count")
                   for source in (raw["vlm"], alerts))
    no_event = (not measured and health["verified"] and alerts["available"]
                and not alerts["truncated"] and not alerts.get("incomplete_camera_02"))
    health["verified_no_event"] = no_event
    logger.info("Camera_02: %s", health)
    return no_event


def _cameras_with_samples(raw_metrics: Dict[str, Any]) -> set:
    """Camera ids with KPI or start-up samples in any source."""
    return {
        cam
        for source in ("vlm", "alerts")
        for cam in ((raw_metrics.get(source) or {}).get("ids") or {})
        if cam != AGGREGATE_VLM_ID
    }


def _select_from_source(
    source: str,
    data: Dict[str, Any],
    new_component: Optional[str],
    metric_type: str,
    scope: str,
    required_cameras: Optional[Iterable[str]] = None,
) -> Optional[Dict[str, Any]]:
    """KPI latency from one source, or None when it has no KPI-window samples.

    Returns a selection with latency_ms=None when the source has samples but
    not for a camera the KPI requires (the new camera, or in all_cameras
    scope any active camera in *required_cameras*); that iteration is INVALID
    rather than silently dropping the camera or using another source.
    """
    key = f"{metric_type}_ms"
    ids = data.get("ids") or {}
    measured = {k: v["measured"] for k, v in ids.items() if v["measured"]["count"] > 0}
    startup_count = _startup_total(data)
    if not measured:
        return None

    cameras = {k: v for k, v in measured.items() if k != AGGREGATE_VLM_ID}
    per_camera = _per_camera(data, key)
    selection = {
        "latency_ms": None, "source": source, "scope": scope, "camera": None,
        "sample_count": 0, "startup_sample_count": startup_count,
        "per_camera": per_camera, "reason": "",
    }

    if new_component and new_component not in cameras:
        selection["reason"] = (
            f"{source} has no {metric_type} samples for new camera {new_component} in window"
        )
        return selection

    if scope == "all_cameras" and required_cameras:
        missing = sorted(set(required_cameras) - set(cameras))
        if missing:
            selection["reason"] = (
                f"{source} has no {metric_type} samples in window for active "
                f"camera(s) {', '.join(missing)}"
            )
            return selection

    # Every evaluated camera must have a valid statistic; a 0 ms camera
    # must not hide behind another camera's larger worst-case value.
    evaluated = (
        [new_component] if scope == "new_camera" and new_component else list(cameras)
    )
    invalid = sorted(cam for cam in evaluated if not cameras[cam][key] > 0)
    if invalid:
        selection["reason"] = (
            f"{source} has non-positive {metric_type} for camera(s) "
            + ", ".join(f"{cam}={cameras[cam][key]}" for cam in invalid)
        )
        return selection

    if scope == "new_camera" and new_component:
        stats = cameras[new_component]
        selection.update(latency_ms=stats[key], camera=new_component,
                         sample_count=stats["count"],
                         reason=f"{source} {metric_type} for new camera {new_component}")
    elif cameras:
        worst = max(cameras, key=lambda cam: cameras[cam][key])
        selection.update(
            latency_ms=cameras[worst][key], camera=worst,
            sample_count=sum(v["count"] for v in cameras.values()),
            reason=f"{source} {metric_type}, worst of {len(cameras)} camera(s): {worst}",
        )
    else:
        stats = measured[AGGREGATE_VLM_ID]
        selection.update(latency_ms=stats[key], sample_count=stats["count"],
                         reason=f"{source} {metric_type} from aggregate id (no per-camera ids)")
    return selection


def _determine_status(
    selection: Dict[str, Any],
    got_alert: bool,
    new_component: Optional[str],
    target_latency_ms: float,
) -> tuple:
    """DECISION: PASS / FAIL / INVALID for one iteration, plus the reason.

    A missing or non-positive measurement is INVALID, never PASS.
    """
    latency = selection.get("latency_ms")
    if new_component and not got_alert:
        return STATUS_FAIL, f"no alert from {new_component}"
    if not new_component and not got_alert and latency is None:
        return STATUS_FAIL, "no baseline alert"
    if latency is None or selection.get("sample_count", 0) <= 0:
        return STATUS_INVALID, f"no valid latency: {selection.get('reason', '')}"
    if latency <= 0:
        return STATUS_INVALID, f"non-positive latency {latency:.0f}ms"
    if latency <= target_latency_ms:
        return STATUS_PASS, f"{latency:.0f}ms <= {target_latency_ms:.0f}ms"
    return STATUS_FAIL, f"{latency:.0f}ms > {target_latency_ms:.0f}ms"


def _is_recoverable_invalid(reason: str) -> bool:
    """Only absent camera evidence and POI readiness timeouts are recoverable."""
    text = reason.lower()
    return (
        "poi startup timeout, missing cameras:" in text
        or (
            "no valid latency:" in text
            and ("has no " in text or "no vlm or alerts samples" in text)
        )
    )


# ---------------------------------------------------------------------------
# poi_scaling helper loader (loads from POI benchmark/ folder)
# ---------------------------------------------------------------------------

def _load_poi_scaling(app_dir: str):
    """Import poi_scaling from person-of-interest/benchmark/."""
    import importlib.util
    scaling_path = os.path.abspath(
        os.path.join(app_dir, "benchmark", "poi_scaling.py")
    )
    if not os.path.exists(scaling_path):
        raise FileNotFoundError(f"poi_scaling.py not found at {scaling_path}")
    spec = importlib.util.spec_from_file_location("poi_scaling", scaling_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load poi_scaling from {scaling_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    if len(sys.argv) > 1 and sys.argv[1] in {"generate", "clean", "down"}:
        _run_subcommand()
        return

    parser = argparse.ArgumentParser(description="Stream Density Benchmark")
    parser.add_argument("--poi_scripts_dir", required=True)
    parser.add_argument("--app_dir", required=True)
    parser.add_argument("--target_latency_ms", type=float, default=2000)
    parser.add_argument("--latency_metric", choices=["avg", "max"], default="avg")
    parser.add_argument("--scene_increment", type=int, default=1)
    parser.add_argument("--init_duration", type=int, default=45)
    parser.add_argument("--stabilise_duration", type=int, default=30)
    parser.add_argument("--max_iterations", type=int, default=50)
    parser.add_argument("--max_alert_wait", type=int, default=180)
    parser.add_argument("--benchmark_duration", type=int, default=120)
    parser.add_argument("--single_run", action="store_true")
    parser.add_argument("--scenes", type=int, default=1)
    parser.add_argument("--results_dir", default="./results")
    parser.add_argument("--resource_config", default="")
    parser.add_argument("--latency_window", choices=["steady_state", "startup_inclusive"],
                        default="steady_state",
                        help="steady_state excludes samples captured before stabilisation "
                             "ended (reported separately); startup_inclusive keeps them")
    parser.add_argument("--measure_duration", type=int, default=120,
                        help="Seconds to collect after stabilisation (steady_state only)")
    parser.add_argument("--latency_scope", choices=["all_cameras", "new_camera"],
                        default="all_cameras",
                        help="all_cameras: target must hold for every active camera; "
                             "new_camera: only the camera added this iteration")
    parser.add_argument("--vlm_application", default="Person-of-Interest",
                        help="Only VLM samples with this application= value are used "
                             "(empty string disables the filter)")
    parser.add_argument("--camera_02_policy", choices=["strict", "verify_frames"],
                        default=os.environ.get("POI_CAMERA_02_POLICY", "strict"),
                        help="Experimental: verify Camera_02 MQTT frame coverage for silent windows")
    parser.add_argument("--camera_02_tail_seconds", type=int,
                        default=os.environ.get("POI_CAMERA_02_TAIL_SECONDS", "0"),
                        help="Diagnostic MQTT observation after the window; does not extend the KPI")

    args = parser.parse_args()
    if args.camera_02_policy not in ("strict", "verify_frames"):
        parser.error("Invalid POI_CAMERA_02_POLICY")

    config = BenchmarkConfig(
        target_latency_ms=args.target_latency_ms,
        latency_metric=args.latency_metric,
        scene_increment=args.scene_increment,
        init_duration=args.init_duration,
        stabilise_duration=args.stabilise_duration,
        max_iterations=args.max_iterations,
        max_alert_wait=args.max_alert_wait,
        benchmark_duration=args.benchmark_duration,
        single_run=args.single_run,
        single_run_scenes=args.scenes,
        results_dir=args.results_dir,
        latency_window=args.latency_window,
        measure_duration=args.measure_duration,
        latency_scope=args.latency_scope,
        vlm_application=args.vlm_application,
        camera_02_policy=args.camera_02_policy,
        camera_02_tail_seconds=args.camera_02_tail_seconds,
    )

    benchmark = StreamDensityBenchmark(
        config=config,
        poi_scripts_dir=args.poi_scripts_dir,
        app_dir=args.app_dir,
        resource_config=args.resource_config,
    )

    results = benchmark.run()
    if results["status"] == STATUS_INVALID:
        sys.exit(2)
    sys.exit(0 if results["met_target"] else 1)


def _run_subcommand() -> None:
    """Handle generate / clean / down subcommands via poi_scaling.py."""
    import shutil
    sub = sys.argv[1]
    parser = argparse.ArgumentParser(description=f"{sub} helper")
    parser.add_argument("command")
    parser.add_argument("app_dir")
    parser.add_argument("--scenes", type=int, default=1)
    parser.add_argument("--resource_config", default="")
    args = parser.parse_args()

    ps = _load_poi_scaling(args.app_dir)

    if sub == "generate":
        ps.set_stream_density(args.app_dir, args.scenes)
        ps.generate_dlstreamer_config(args.app_dir, args.scenes)
        ps.generate_cameras_override(args.app_dir, args.scenes)
        ps.reinit_env(args.app_dir, resource_config=args.resource_config)
        print(f"Generated overrides for {args.scenes} scene(s).")

    elif sub == "clean":
        bak = ps.zone_config_path(args.app_dir).with_suffix(".json.bak")
        if bak.exists():
            shutil.copy2(bak, ps.zone_config_path(args.app_dir))
            bak.unlink()
        else:
            ps.set_stream_density(args.app_dir, 1)
        ps.generate_dlstreamer_config(args.app_dir, 1)
        ps.clean_cameras_override(args.app_dir)
        ps.reinit_env(args.app_dir, resource_config=args.resource_config)
        print("Cleaned stream-density overrides.")

    elif sub == "down":
        ps.docker_compose(args.app_dir, "down -t 30 --volumes --remove-orphans")
        ps.clean_cameras_override(args.app_dir)
        print("Brought down stream-density services.")


if __name__ == "__main__":
    main()