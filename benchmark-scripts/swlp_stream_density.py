#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation.
# SPDX-License-Identifier: Apache-2.0

"""
Suspicious Activity Detection (SAD) Stream Density Benchmark

Iteratively increases the number of camera/scene pipelines until end-to-end
latency exceeds a configurable threshold.

Scaling is achieved by:
  1. Updating ``stream_density`` in ``zone_config.json``
  2. Re-running ``init.sh`` to regenerate ``.env`` + DLStreamer pipeline config
  3. Generating ``docker-compose.cameras.yaml`` with additional RTSP camera
     streams (``sad-lp-cams-N``) for each new camera
  4. Restarting ``scene-import`` (imports cloned scenes into SceneScape),
     ``sad-lp-cams-*``, ``lp-video`` (DLStreamer), and ``scene-understanding-service``
  5. Reloading the scene controller and region analytics after scene import

For an explicit single-camera scene, a read-only override supplies the scaled
scene list without modifying the source YAML. After all scenes produce BA
round trips, warm up and measure only the stabilisation window. Require
coverage of every scene, at least three BA round trips overall and at least
one complete VLM pair from the active application file. One or two pairs
trigger a warning. BA latency never substitutes for VLM latency.
Incomplete windows are retried at the same density up to three attempts,
subject to the iteration limit. A diagnostic baseline is not a final KPI.
If those retries, or two scene-readiness attempts, fail above a previously
passing density, the real pipeline is stepped down. Recovery accepts a
density only after two consecutive fresh, complete passing windows. It does
not recalibrate the original one-scene throughput baseline.

Sub-commands
------------
run       Full automated stream-density loop.
generate  Write a ``docker-compose.cameras.yaml`` override for *N* scenes.
clean     Revert overrides and set ``stream_density`` back to 1.
down      Tear down all services.

Environment variables
---------------------
TARGET_LATENCY_MS       Latency threshold in ms  (default: 30000)
LATENCY_METRIC          Which metric to compare: avg | max  (default: avg)
SCENE_INCREMENT         Scenes to add per iteration  (default: 1)
INIT_DURATION           Warm-up seconds after all scenes are ready (default: 90)
STABILISE_DURATION      Measurement seconds after warm-up (default: 30)
RESULTS_DIR             Where to write results  (default: ./results)
MAX_ITERATIONS          Safety cap on iterations  (default: 50)
"""

import argparse
import csv
import glob
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Dict, List, Optional

import psutil
import yaml

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if v is not None:
        try:
            return int(v)
        except ValueError:
            logger.warning("Invalid %s=%s, using default %d", name, v, default)
    return default


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    if v is not None:
        try:
            return float(v)
        except ValueError:
            logger.warning("Invalid %s=%s, using default %.1f", name, v, default)
    return default


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class IterationResult:
    """Metrics captured during one iteration."""
    num_scenes: int
    latency_ms: float  # chosen metric (avg or max)
    latency_details: Dict[str, float] = field(default_factory=dict)
    passed: bool = False
    memory_percent: float = 0.0
    cpu_percent: float = 0.0
    timestamp: str = ""
    # Throughput metrics
    actual_samples: int = 0
    expected_samples: int = 0
    throughput_ratio: float = 1.0  # actual / expected (1.0 = healthy)
    samples_per_scene: float = 0.0
    scene_counts: Dict[str, int] = field(default_factory=dict)
    measurement_seconds: float = 0.0


@dataclass
class StreamDensityResult:
    """Aggregate result of the full stream-density run."""
    target_latency_ms: float = 30000.0
    max_scenes: int = 0
    met_target: bool = False
    iterations: List[IterationResult] = field(default_factory=list)
    best_iteration: Optional[IterationResult] = None
    evidence: List[IterationResult] = field(default_factory=list)
    recovery_reason: Optional[str] = None
    recovery_failed_density: Optional[int] = None
    recovery_confirmed_density: Optional[int] = None
    # Only populated for recovery, where a confirmed fallback is explicitly
    # not an observed performance limit.
    performance_limit_established: Optional[bool] = None


# ---------------------------------------------------------------------------
# Helpers – zone_config.json manipulation
# ---------------------------------------------------------------------------

def _zone_config_path(app_dir: str) -> Path:
    """Resolve zone_config.json exactly like storewide-loss-prevention scenescape/scripts/zone-config.sh."""
    app = Path(app_dir).resolve()
    override = os.environ.get("ZONE_CONFIG", "").strip()
    if override:
        path = Path(override)
        return path if path.is_absolute() else app / path
    if (app / "configs" / "usecase").is_dir():
        use_case = os.environ.get("USE_CASE", "retail").strip().lower() or "retail"
        return app / "configs" / "usecase" / use_case / "zone_config.json"
    return app / "configs" / "zone_config.json"


def _read_zone_config(app_dir: str) -> dict:
    p = _zone_config_path(app_dir)
    if not p.is_file():
        raise SystemExit(
            f"ERROR: zone_config.json not found at {p}. Run 'make gen-zone-config USE_CASE=<use case>' "
            "or set ZONE_CONFIG; the legacy configs/zone_config.json is not used as a fallback."
        )
    with open(p) as f:
        return json.load(f)


def _write_zone_config(app_dir: str, cfg: dict) -> None:
    p = _zone_config_path(app_dir)
    # Keep a backup before first write
    bak = p.with_suffix(".json.bak")
    if not bak.exists():
        shutil.copy2(p, bak)
    with open(p, "w") as f:
        json.dump(cfg, f, indent=2)
    logger.info("Updated %s  (stream_density=%s)", p, cfg.get("stream_density"))


def _set_stream_density(app_dir: str, density: int) -> None:
    cfg = _read_zone_config(app_dir)
    cfg["stream_density"] = density
    _write_zone_config(app_dir, cfg)


# ---------------------------------------------------------------------------
# Helpers – docker compose
# ---------------------------------------------------------------------------

def _wait_for_ovms_ready(timeout: int = 180, poll_interval: int = 5) -> bool:
    """Block until OVMS reports all models ready via its health endpoint."""
    import urllib.request
    import urllib.error
    # Host-side REST port from the app compose file; port 9000 belongs to the SAD MCP service.
    port = os.environ.get("OVMS_REST_PORT", "").strip() or "8003"
    url = f"http://localhost:{port}/v2/health/ready"
    deadline = time.monotonic() + timeout
    logger.info("Polling OVMS readiness at %s (timeout %ds) …", url, timeout)
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    logger.info("OVMS is ready")
                    return True
        except Exception:
            pass
        time.sleep(poll_interval)
    logger.error("OVMS did not become ready after %ds", timeout)
    return False


def _compose_cmd(app_dir: str) -> str:
    """Build the base ``docker compose`` invocation matching the main Makefile."""
    scenescape_dir = str(Path(app_dir) / ".." / "scenescape")
    scenescape_compose = os.path.join(scenescape_dir, "docker-compose.yaml")
    lp_compose = os.path.join(app_dir, "docker", "docker-compose.yaml")
    env_file = os.path.join(app_dir, "docker", ".env")

    parts = [
        "docker compose",
        f"--project-directory {shlex.quote(app_dir)}",
        f"--env-file {shlex.quote(env_file)}",
        f"-f {shlex.quote(scenescape_compose)}",
        f"-f {shlex.quote(lp_compose)}",
    ]
    # Mirror the Makefile: include the NPU device-mapping override when the
    # active resource config enables any NPU device (DETECT_DEVICE or REID_DEVICE).
    resource_config = os.environ.get("RESOURCE_CONFIG",
                                     os.path.join(app_dir, "configs", "res", "all-gpu-cpu.env"))
    npu_override = os.path.join(app_dir, "docker", "docker-compose.npu.yaml")
    if os.path.isfile(npu_override) and os.path.isfile(resource_config):
        try:
            with open(resource_config) as _rc:
                _rc_text = _rc.read()
            if re.search(r'^(DETECT_DEVICE|REID_DEVICE)=NPU$', _rc_text, re.MULTILINE):
                parts.append(f"-f {shlex.quote(npu_override)}")
        except OSError:
            pass
    # Layer in cameras override if it exists
    cameras_override = os.path.join(app_dir, "docker", "docker-compose.cameras.yaml")
    if os.path.isfile(cameras_override):
        parts.append(f"-f {shlex.quote(cameras_override)}")
    return " ".join(parts)


def _docker_compose(app_dir: str, action: str, timeout: int = 60) -> int:
    cmd = f"{_compose_cmd(app_dir)} {action}"
    logger.info("Running: %s", cmd)
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0 and "down" not in action:
        logger.warning("docker compose stderr:\n%s", result.stderr[-500:])
    return result.returncode


def _run_cmd(cmd: str) -> subprocess.CompletedProcess:
    """Run a shell command, log it, and return the result."""
    logger.debug("Running: %s", cmd)
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def _delete_cloned_scenes(app_dir: str, num_scenes: int) -> None:
    """Delete previously-cloned scenes from SceneScape via REST API."""
    import re as _re
    import ssl
    import urllib.request
    import urllib.error

    env_file = os.path.join(app_dir, "docker", ".env")
    supass = ""
    if os.path.isfile(env_file):
        for line in open(env_file):
            if line.startswith("SUPASS="):
                supass = line.strip().split("=", 1)[1]
                break
    if not supass:
        logger.warning("Could not read SUPASS from .env — skipping scene cleanup")
        return

    base_url = "https://localhost/api/v1"
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    # Authenticate
    auth_data = json.dumps({"username": "admin", "password": supass}).encode()
    req = urllib.request.Request(
        f"{base_url}/auth", data=auth_data,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=ctx) as resp:
            token = json.loads(resp.read()).get("token", "")
    except Exception as e:
        logger.warning("Failed to authenticate with SceneScape API: %s", e)
        return
    if not token:
        return

    auth_header = {"Authorization": f"Token {token}"}

    # List scenes
    req = urllib.request.Request(f"{base_url}/scenes", headers=auth_header)
    try:
        with urllib.request.urlopen(req, context=ctx) as resp:
            scenes = json.loads(resp.read()).get("results", [])
    except Exception:
        return

    # Delete cloned scenes ("<base scene>-N"), never unrelated scenes.
    base = _read_base_config(app_dir)
    clone_scene_re = _re.compile(rf"^{_re.escape(base['scene_name'])}-\d+$", _re.IGNORECASE)
    clone_camera_re = _re.compile(rf"^{_re.escape(base['camera_name'])}-\d+$")
    for scene in scenes:
        name = scene.get("name", "")
        uid = scene.get("uid", "")
        if clone_scene_re.match(name):
            logger.info("Deleting cloned scene: %s (%s)", name, uid)
            req = urllib.request.Request(
                f"{base_url}/scene/{uid}",
                method="DELETE", headers=auth_header)
            try:
                urllib.request.urlopen(req, context=ctx)
            except urllib.error.HTTPError as e:
                logger.warning("  DELETE failed (%s): %s", e.code, e.reason)

    # Delete orphaned cameras (cloned camera names with -N suffix)
    # These must be cleaned up or SceneScape rejects re-import with
    # "orphaned camera with the name '...' already exists."
    req = urllib.request.Request(f"{base_url}/cameras", headers=auth_header)
    try:
        with urllib.request.urlopen(req, context=ctx) as resp:
            cameras = json.loads(resp.read()).get("results", [])
    except Exception:
        cameras = []
    for cam in cameras:
        cam_name = cam.get("name", "")
        cam_id = cam.get("uid", cam.get("id", cam.get("sensor_id", "")))
        if clone_camera_re.match(cam_name) and cam_id:
            logger.info("Deleting orphaned camera: %s (%s)", cam_name, cam_id)
            req = urllib.request.Request(
                f"{base_url}/camera/{cam_id}",
                method="DELETE", headers=auth_header)
            try:
                urllib.request.urlopen(req, context=ctx)
            except urllib.error.HTTPError as e:
                logger.warning("  DELETE camera failed (%s): %s", e.code, e.reason)


# ---------------------------------------------------------------------------
# Helpers – cameras override generation  (REAL pipeline scaling)
# ---------------------------------------------------------------------------

def _read_base_config(app_dir: str) -> dict:
    """Read base camera/scene/video config from zone_config.json."""
    cfg = _read_zone_config(app_dir)
    scenes = cfg.get("scenes", [])
    cameras = cfg.get("cameras", [])
    if cameras and isinstance(cameras[0], dict):
        camera = cameras[0].get("name", "")
        video = cameras[0].get("video", "")
        scene_name = cfg.get("scene_name", "")
    elif scenes:
        s = scenes[0]
        camera = (s.get("cameras") or [s.get("camera_name", "lp-camera1")])[0]
        video = s.get("video_file", "lp-camera1.mp4")
        scene_name = s.get("scene_name", "")
    else:
        camera = cfg.get("camera_name", "lp-camera1")
        video = cfg.get("video_file", "lp-camera1.mp4")
        scene_name = cfg.get("scene_name", "")
    if not camera or not video or not scene_name:
        raise SystemExit(
            f"ERROR: {_zone_config_path(app_dir)} needs scene_name and a first camera with name and video"
        )
    return {"camera_name": camera, "video_file": video, "scene_name": scene_name}


def _scaled_scene_config(app_dir: str, base: dict, num_scenes: int) -> Optional[Path]:
    source = _zone_config_path(app_dir).with_name("scene-config.yaml")
    if num_scenes == 1 or not source.is_file():
        return None

    config = yaml.safe_load(source.read_text())
    # SUS consumes explicit scenes verbatim, even when STREAM_DENSITY is set.
    if "scenes" not in config:
        return None
    scenes = config["scenes"]
    camera = base["camera_name"]
    if (len(scenes) != 1 or scenes[0].get("scene_name") != base["scene_name"]
            or scenes[0].get("cameras") != [camera]):
        raise ValueError(f"Expected one matching base scene and camera in {source}")
    original = scenes[0]
    for index in range(2, num_scenes + 1):
        name = f"{base['scene_name']}-{index}"
        cam = f"{camera}-{index}"
        clone = dict(original, scene_name=name, cameras=[cam])
        if "scene_zip" in original:
            clone["scene_zip"] = name.replace(" ", "-").lower() + ".zip"
        if "sample_video_urls" in original:
            clone["sample_video_urls"] = {cam: original["sample_video_urls"][camera]}
        scenes.append(clone)
    config["stream_density"] = num_scenes
    output = Path(app_dir).resolve() / "docker" / "scene-config.density.yaml"
    output.write_text(yaml.safe_dump(config, sort_keys=False))
    return output


def _generate_cameras_override(app_dir: str, num_scenes: int) -> None:
    """
    Generate ``docker-compose.cameras.yaml`` that adds real RTSP camera
    streams for each additional camera beyond the base one.

    Use distinct service names so Compose does not inherit the disabled
    camera2 profile from SWLP's lp-cams-2 service.
    """
    override_path = Path(app_dir) / "docker" / "docker-compose.cameras.yaml"
    base = _read_base_config(app_dir)
    base_camera = base["camera_name"]
    base_video = base["video_file"]
    scene_config = _scaled_scene_config(app_dir, base, num_scenes)

    with open(override_path, "w") as f:
        f.write("# Auto-generated by swlp_stream_density.py — do not edit\n")
        f.write(f"# Stream density: {num_scenes} scenes\n\n")
        f.write("services:\n")

        # Additional RTSP camera streams (camera 2..N)
        for i in range(2, num_scenes + 1):
            cam_name = f"{base_camera}-{i}"
            svc_name = f"sad-lp-cams-{i}"
            f.write(f"  {svc_name}:\n")
            f.write(f"    image: linuxserver/ffmpeg:version-8.0-cli\n")
            f.write(f'    command: "-nostdin -re -stream_loop -1 '
                    f'-i /workspace/media/{base_video} '
                    f'-c:v copy -an -f rtsp -rtsp_transport tcp '
                    f'rtsp://mediaserver:8554/{cam_name}"\n')
            f.write(f"    volumes:\n")
            f.write(f"      - vol-sample-data:/workspace/media\n")
            f.write(f"    networks:\n")
            f.write(f"      - storewide-lp\n")
            f.write(f"    depends_on:\n")
            f.write(f"      - mediaserver\n")
            f.write(f'    restart: "no"\n')
            f.write(f"\n")

        # Override scene-understanding-service to set STREAM_DENSITY
        f.write(f"  scene-understanding-service:\n")
        f.write(f"    environment:\n")
        f.write(f"      STREAM_DENSITY: \"{num_scenes}\"\n")
        if scene_config:
            f.write("    volumes:\n")
            f.write(f"      - {json.dumps(str(scene_config) + ':/app/configs/scene-config.yaml:ro')}\n")

    logger.info("Generated cameras override: %s  (%d scenes, %d extra RTSP streams)",
                override_path, num_scenes, max(0, num_scenes - 1))


def _generate_dlstreamer_config(app_dir: str, num_scenes: int) -> None:
    """
    Generate a multi-pipeline DLStreamer config.json for N cameras.

    Reads the **rendered** config (output of init.sh, with all pipeline
    variables like DECODE, QUEUE_OPTIONS etc. already resolved) and
    duplicates the base pipeline entry for each additional camera.

    IMPORTANT: This must run AFTER _reinit_env() so that init.sh has
    already produced a fully-resolved single-camera config.
    """
    scenescape_dir = Path(app_dir) / ".." / "scenescape"
    app_name = Path(app_dir).name

    base = _read_base_config(app_dir)
    base_camera = base["camera_name"]

    # Resolve the rendered config path that init.sh generated.
    # Preferred source: PIPELINE_CONFIG in app docker/.env.
    # Fallbacks keep compatibility with older naming conventions.
    env_file = Path(app_dir) / "docker" / ".env"
    output_path: Optional[Path] = None
    if env_file.exists():
        try:
            for line in env_file.read_text().splitlines():
                if line.startswith("PIPELINE_CONFIG="):
                    cfg_path = line.split("=", 1)[1].strip()
                    if cfg_path:
                        candidate = Path(cfg_path)
                        if candidate.exists():
                            output_path = candidate
                    break
        except OSError:
            pass

    if output_path is None:
        legacy = scenescape_dir / "dlstreamer-pipeline-server" / f"{app_name}-pipeline-config.json"
        camera_specific = scenescape_dir / "dlstreamer-pipeline-server" / f"{app_name}-{base_camera}-pipeline-config.json"
        if legacy.exists():
            output_path = legacy
        elif camera_specific.exists():
            output_path = camera_specific
        else:
            matches = sorted((scenescape_dir / "dlstreamer-pipeline-server").glob(f"{app_name}-*-pipeline-config.json"))
            if matches:
                output_path = matches[0]

    # Read the rendered config that init.sh just produced (all {{VAR}} resolved)
    if output_path is None or not output_path.exists():
        logger.error(
            "Rendered DLStreamer config not found under %s for app '%s' — did init.sh run?",
            scenescape_dir / "dlstreamer-pipeline-server",
            app_name,
        )
        return

    with open(output_path) as fh:
        rendered_cfg = json.load(fh)

    base_pipeline = rendered_cfg["config"]["pipelines"][0]

    pipelines = []
    for i in range(1, num_scenes + 1):
        cam_name = base_camera if i == 1 else f"{base_camera}-{i}"
        # Deep-copy pipeline and update for this camera
        pipeline_str = json.dumps(base_pipeline)
        pipeline_str = pipeline_str.replace(base_camera, cam_name)
        pipeline = json.loads(pipeline_str)
        pipeline["name"] = f"reid_{cam_name}"
        pipelines.append(pipeline)

    output_cfg = {
        "config": {
            "logging": rendered_cfg["config"].get("logging", {
                "C_LOG_LEVEL": "INFO",
                "PY_LOG_LEVEL": "INFO"
            }),
            "pipelines": pipelines,
        }
    }

    with open(output_path, "w") as fh:
        json.dump(output_cfg, fh, indent=2)

    logger.info("Generated DLStreamer config: %s  (%d pipelines)", output_path, len(pipelines))


def _reinit_env(app_dir: str) -> None:
    """
    Re-run init.sh against the same zone_config.json this helper edits, so .env
    (including STREAM_DENSITY for scene-import) matches the requested density.
    """
    init_script = Path(app_dir) / ".." / "scenescape" / "scripts" / "init.sh"
    if not init_script.exists():
        raise RuntimeError(f"init.sh not found at {init_script}")

    zone_config = _zone_config_path(app_dir)
    density = int(_read_zone_config(app_dir).get("stream_density") or 1)
    env = {**os.environ, "ZONE_CONFIG": str(zone_config), "STREAM_DENSITY": str(density)}
    cmd = f"bash {shlex.quote(str(init_script))} {shlex.quote(app_dir)}"
    logger.info("Re-running init.sh with ZONE_CONFIG=%s STREAM_DENSITY=%d …", zone_config, density)
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"init.sh failed (exit {result.returncode}):\n{result.stderr[-500:]}")
    logger.info("init.sh completed — .env updated")


def _wait_for_web_healthy(timeout: int = 300) -> None:
    """Block until storewide-lp-web-1 is healthy or timeout expires."""
    for attempt in range(timeout // 5):
        result = subprocess.run(
            "docker inspect storewide-lp-web-1 --format '{{.State.Health.Status}}'",
            shell=True, capture_output=True, text=True)
        status = result.stdout.strip()
        if status == "healthy":
            logger.info("Web container is healthy (after %ds)", attempt * 5)
            return
        if attempt % 6 == 0:
            logger.info("  web status: %s  (waiting…)", status)
        time.sleep(5)
    raise TimeoutError(f"Web container did not become healthy after {timeout}s")


def _scale_pipeline_services(app_dir: str, num_scenes: int) -> None:
    """
    Scale the actual video pipeline to N cameras.

    Steps:
      1. Generate DLStreamer config with N pipelines
      2. Generate docker-compose.cameras.yaml with N-1 extra RTSP streams
      3. Re-run init.sh to update .env (STREAM_DENSITY)
      4. Restart scene-import → imports cloned scenes
      5. Recreate lp-video → picks up new DLStreamer config
      6. Recreate scene-understanding-service → subscribes to new scene topics
    """
    logger.info("Scaling to %d scene(s) …", num_scenes)

    # Update config files
    # Note: _reinit_env must run BEFORE _generate_dlstreamer_config because
    # init.sh overwrites the DLStreamer config with a single-camera template.
    _set_stream_density(app_dir, num_scenes)
    _generate_cameras_override(app_dir, num_scenes)
    _reinit_env(app_dir)
    _generate_dlstreamer_config(app_dir, num_scenes)

    # Bring up any new camera services defined in the override
    logger.info("Starting new camera streams …")
    _docker_compose(app_dir, "up -d --no-recreate")

    # Wait for the web container to become healthy (needed after cold start)
    _wait_for_web_healthy()

    # Clean up leftover extract directories inside the web container so
    # SceneScape's ImportScene.extractZip() doesn't find stale JSON files
    # from previous iterations (it uses exist_ok=True without clearing).
    logger.info("Cleaning stale scene-import extract dirs in web container …")
    clone_prefix = _read_base_config(app_dir)["scene_name"].replace(" ", "-").lower()
    if re.fullmatch(r"[a-z0-9._-]+", clone_prefix):
        _run_cmd("docker exec storewide-lp-web-1 bash -c "
                 f"'rm -rf /workspace/media/{clone_prefix}-[0-9]*'")
    else:
        logger.warning("Skipping extract-dir cleanup: unexpected scene name prefix %r", clone_prefix)

    # Also delete previously-cloned scenes from SceneScape DB via REST API
    # so re-import succeeds (scenes with duplicate names are rejected).
    _delete_cloned_scenes(app_dir, num_scenes)

    # Re-run scene-import to import cloned scenes for new cameras
    logger.info("Re-running scene-import for %d scenes …", num_scenes)
    compose = shlex.split(_compose_cmd(app_dir))
    subprocess.run([*compose, "rm", "-f", "-s", "scene-import"], check=True, timeout=60)
    subprocess.run([*compose, "up", "-d", "scene-import"], check=True, timeout=120)
    importer = subprocess.run([*compose, "ps", "-aq", "scene-import"],
                              capture_output=True, text=True, check=True, timeout=30)
    containers = importer.stdout.split()
    if len(containers) != 1:
        raise RuntimeError(f"Expected one scene-import container, found {len(containers)}")
    container = containers[0]
    status = subprocess.run(["docker", "wait", container], capture_output=True,
                            text=True, check=True, timeout=120)
    if status.stdout.strip() != "0":
        raise RuntimeError(f"Scene import failed: {status.stdout.strip()}")
    if num_scenes > 1:
        # Both services cache the scene topology independently.
        services = subprocess.run([*compose, "config", "--services"], capture_output=True,
                                  text=True, check=True, timeout=30).stdout.splitlines()
        for service in ("scene", "analytics"):
            if service not in services:
                continue
            subprocess.run([*compose, "restart", "--no-deps", service], check=True, timeout=60)
    time.sleep(15)

    # Force-recreate lp-video so updated DLStreamer config is mounted
    logger.info("Recreating lp-video (DLStreamer) with new config …")
    subprocess.run([*compose, "up", "-d", "--force-recreate", "--no-deps", "lp-video"],
                   check=True, timeout=120)

    # Force-recreate scene-understanding-service to pick up new env / scene subscriptions
    logger.info("Recreating scene-understanding-service …")
    subprocess.run([*compose, "up", "-d", "--force-recreate", "--no-deps",
                    "scene-understanding-service"], check=True, timeout=120)


def _clean_cameras_override(app_dir: str) -> None:
    (Path(app_dir) / "docker" / "scene-config.density.yaml").unlink(missing_ok=True)
    override_path = Path(app_dir) / "docker" / "docker-compose.cameras.yaml"
    if override_path.exists():
        override_path.unlink()
        logger.info("Removed %s", override_path)


# ---------------------------------------------------------------------------
# Latency collection
# ---------------------------------------------------------------------------

def _collect_latency_from_docker_logs(start: datetime, end: datetime):
    """
    Extract end-to-end latency from scene-understanding-service docker logs.

    Measures the time between "Published BA request" (last_frame_ts) and the
    corresponding "BA queue: status update" (timestamp) for the same person_id
    + region_id pair.

    Return latency statistics and counts of unambiguous pairs per scene.
    """
    container = "storewide-lp-scene-understanding-service-1"
    result = subprocess.run(
        ["docker", "logs", "--since", start.isoformat(), "--until", end.isoformat(), container],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True, timeout=30)

    # Parse structured JSON log lines
    ba_requests = defaultdict(dict)
    counts = Counter()
    latencies: list = []

    for line in result.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue

        event = entry.get("event", "")
        person_id = entry.get("person_id", "")
        region_id = entry.get("region_id", "")
        key = (person_id, region_id)
        scene = entry.get("scene_id") or entry.get("scene_name")
        if person_id == "" or region_id == "":
            continue

        if event == "Published BA request":
            last_frame_ts = entry.get("last_frame_ts", "")
            if last_frame_ts and scene is not None:
                try:
                    ts = datetime.fromisoformat(last_frame_ts.replace("Z", "+00:00"))
                    if ts.tzinfo and start <= ts < end:
                        ba_requests[key][scene] = ts
                except (ValueError, TypeError):
                    pass

        elif event == "BA queue: status update" and key in ba_requests:
            pending = ba_requests[key]
            # Some BA versions omit scene_id on replies. Never guess between clones.
            if scene is None:
                if len(pending) != 1:
                    logger.warning("Ambiguous BA reply for %s; discarding pending pairs", key)
                    del ba_requests[key]
                    continue
                scene = next(iter(pending))
            if scene not in pending:
                continue
            frame = pending.pop(scene)
            if not pending:
                del ba_requests[key]
            ts_str = entry.get("timestamp", "")
            if ts_str:
                try:
                    ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                    if ts.tzinfo and frame < ts < end:
                        delta_ms = (ts - frame).total_seconds() * 1000
                        latencies.append(delta_ms)
                        counts[scene] += 1
                except (ValueError, TypeError):
                    pass

    stats: Dict[str, float] = {}
    if latencies:
        stats["e2e_latency_count"] = len(latencies)
        stats["e2e_latency_avg_ms"] = mean(latencies)
        stats["e2e_latency_median_ms"] = median(latencies)
        stats["e2e_latency_min_ms"] = min(latencies)
        stats["e2e_latency_max_ms"] = max(latencies)
        stats["active_scenes"] = len(counts)
        logger.info("Collected %d BA round-trip latency samples  (avg=%.0fms, active_scenes=%d)",
                     len(latencies), stats["e2e_latency_avg_ms"], stats["active_scenes"])
    else:
        logger.warning("No BA round-trip samples found in docker logs")

    return stats, counts


def _wait_for_scenes(num_scenes, timeout=300):
    start = datetime.now(timezone.utc)
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"SAD startup timeout: expected {num_scenes} active scenes")
        time.sleep(min(5, remaining))
        _, counts = _collect_latency_from_docker_logs(start, datetime.now(timezone.utc))
        logger.info("SAD ready scenes: %d/%d", len(counts), num_scenes)
        if len(counts) == num_scenes:
            return set(counts)


def _collect_latency_from_files(results_dir: str, start: datetime, end: datetime) -> Dict[str, float]:
    """Exclude overlapping event groups before applying the measurement window."""
    scene_dir = Path(results_dir) / "swlp"
    directory = scene_dir if scene_dir.is_dir() else Path(results_dir)
    files = list(directory.glob("vlm_application_metrics*.txt"))
    if len(files) != 1:
        logger.warning("Expected one active SAD application metrics file, found %d", len(files))
        return {"vlm_pair_count": 0}

    since, until = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    events = defaultdict(list)
    with files[0].open() as log:
        for line_number, line in enumerate(log, 1):
            fields = dict(re.findall(r"\b(\w+)=(\S+)", line))
            stream = fields.get("id")
            event = fields.get("event")
            if (fields.get("application") != "Scene-Understanding-Service"
                    or stream not in ("suspcious-activity", "suspicious-activity")
                    or event not in ("start", "end")):
                continue
            timestamp = fields.get("timestamp_ms", "")
            if not timestamp.isdecimal():
                logger.warning("Invalid SAD timestamp at %s:%d", files[0].name, line_number)
                return {"vlm_pair_count": 0}
            events[stream].append((int(timestamp), line_number, event))

    durations = defaultdict(list)
    for stream, records in events.items():
        # Starts are backdated to last_frame_ts. A warmup request can overlap
        # the window; without request IDs neither end can be assigned safely.
        depth = 0
        for ts, line_number, event in sorted(records):
            if event == "start":
                if depth == 0:
                    begin, start_line = ts, line_number
                    ambiguous = False
                elif depth == 1:
                    ambiguous = True
                    logger.warning("Skipping overlapping SAD events at %s:%d", files[0].name, line_number)
                depth += 1
                continue
            if not depth:
                logger.warning("Unmatched SAD end at %s:%d", files[0].name, line_number)
                continue
            depth -= 1
            if not depth and not ambiguous and start_line < line_number and since <= begin < ts < until:
                durations[stream].append(ts - begin)

    stats = {f"vlm_Scene-Understanding-Service_{stream}_avg_ms": mean(values[-20:])
             for stream, values in durations.items()}
    stats["vlm_pair_count"] = sum(map(len, durations.values()))
    return stats


def _extract_latency_value(stats: Dict[str, float], metric: str) -> float:
    """
    Given the latency stats dict, return a single representative latency (ms).

    BA status updates measure queue traffic, not VLM inference latency.
    """
    # Primary: vlm_application_metrics file values
    vlm_values = [v for k, v in stats.items()
                  if k.startswith("vlm_") and k.endswith("_avg_ms")
                  and isinstance(v, (int, float)) and v > 0]
    if vlm_values:
        if metric == "max":
            return max(vlm_values)
        return mean(vlm_values)

    return 0.0


def _clean_metrics(results_dir: str) -> None:
    """
    Archive previous-run metrics files into a timestamped subdirectory
    so they are retained for later analysis, then remove any leftover
    copies from /tmp.
    """
    patterns = [
        "vlm_application_metrics*.txt",
        "vlm_performance_metrics*.txt",
    ]

    # Archive files from results_dir (and its subdirectories) instead of deleting
    archive_dirs = [results_dir]
    if os.path.isdir(results_dir):
        for entry in os.listdir(results_dir):
            sub = os.path.join(results_dir, entry)
            if os.path.isdir(sub) and not entry.startswith("archived_"):
                archive_dirs.append(sub)

    archived_count = 0
    for d in archive_dirs:
        for pat in patterns:
            for f in glob.glob(os.path.join(d, pat)):
                archive_subdir = os.path.join(
                    d, f"archived_{time.strftime('%Y%m%d_%H%M%S')}")
                try:
                    os.makedirs(archive_subdir, exist_ok=True)
                    shutil.move(f, os.path.join(archive_subdir, os.path.basename(f)))
                    archived_count += 1
                except PermissionError:
                    logger.warning("Cannot archive %s (permission denied) — skipping", f)
                except OSError:
                    pass

    if archived_count:
        logger.info("Archived %d metrics file(s) from previous run", archived_count)

    # Only truly delete from /tmp (transient, no need to retain)
    for pat in patterns:
        for f in glob.glob(os.path.join("/tmp", pat)):
            try:
                os.remove(f)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Stream Density Runner
# ---------------------------------------------------------------------------

class SADStreamDensity:
    """
    Iteratively increases the number of camera pipelines until end-to-end
    latency exceeds *target_latency_ms*.

    What gets scaled at each iteration:
      - RTSP camera streams  (sad-lp-cams-N)  → real video feed
      - DLStreamer pipelines (lp-video)    → inference per camera
      - SceneScape scenes    (scene-import) → scene clones in SceneScape DB
      - scene-understanding-service subscriptions  → MQTT topics for each scene

    What stays running untouched:
      - SceneScape core  (web, controller, broker, ntpserv, pgserver, vdms)
      - ovms-vlm          (model server — stateless)
      - behavioral-analysis  (receives per-request work — stateless)
      - seaweedfs          (object storage)
      - alert-service
      - mediaserver        (RTSP relay)
    """

    MEMORY_SAFETY_PERCENT = 90
    INCOMPLETE_RETRY_LIMIT = 3
    READINESS_RETRY_LIMIT = 2
    RECOVERY_ATTEMPT_LIMIT = 4
    RECOVERY_PASS_WINDOWS = 2

    def __init__(
        self,
        app_dir: str,
        target_latency_ms: float,
        latency_metric: str,
        scene_increment: int,
        init_duration: int,
        stabilise_duration: int,
        results_dir: str,
        max_iterations: int,
        single_run: bool = False,
        single_run_scenes: int = 1,
        min_throughput_ratio: float = 0.5,
    ):
        self.app_dir = os.path.abspath(app_dir)
        self.target_latency_ms = target_latency_ms
        self.latency_metric = latency_metric
        self.scene_increment = scene_increment
        self.init_duration = init_duration
        self.stabilise_duration = stabilise_duration
        if init_duration < 0 or stabilise_duration <= 0:
            raise ValueError("SAD needs non-negative warmup and positive measurement duration")
        self.results_dir = os.path.abspath(results_dir)
        self.max_iterations = max_iterations
        self.single_run = single_run
        self.single_run_scenes = single_run_scenes
        self.min_throughput_ratio = min_throughput_ratio
        self.min_ba_samples = 3
        # WSF's baseline-miss hook uses this legacy name for the BA count.
        self.min_vlm_samples = self.min_ba_samples
        os.makedirs(self.results_dir, exist_ok=True)

    # ---- public API -------------------------------------------------------

    def run(self) -> StreamDensityResult:
        """Execute the stream-density loop."""
        self._print_header()
        result = StreamDensityResult(target_latency_ms=self.target_latency_ms)

        num_scenes = self.single_run_scenes if self.single_run else 1
        max_iter = 1 if self.single_run else self.max_iterations
        best: Optional[IterationResult] = None
        baseline_rate = None
        incomplete_attempts = 0
        readiness_attempts = 0
        recovery_reason = None
        recovery_failed_density = None
        passing_densities = set()
        selected = {}

        for iteration in range(1, max_iter + 1):
            print(f"\n{'='*70}")
            print(f"Iteration {iteration}: Testing {num_scenes} scene(s)")
            print(f"{'='*70}")

            # On the first iteration, restart BA and OVMS to get a clean
            # memory baseline (they may carry bloated state from prior runs).
            if iteration == 1:
                logger.info("Restarting behavioral-analysis and ovms-vlm for clean memory baseline …")
                _docker_compose(self.app_dir, "restart ovms-vlm")
                if not _wait_for_ovms_ready():
                    raise RuntimeError("OVMS is not ready; refusing to record measurements")
                _docker_compose(self.app_dir, "restart behavioral-analysis")
                logger.info("Waiting 30s for BA to initialise …")
                time.sleep(30)

            if not self._memory_safe():
                logger.warning("Memory threshold exceeded – stopping.")
                break

            # Clean old metrics before each measurement
            _clean_metrics(self.results_dir)

            # Scale to desired scene count (real pipeline scaling)
            _scale_pipeline_services(self.app_dir, num_scenes)
            try:
                ready_scenes = _wait_for_scenes(num_scenes)
            except TimeoutError:
                if best is not None and num_scenes > best.num_scenes:
                    readiness_attempts += 1
                    if readiness_attempts < self.READINESS_RETRY_LIMIT:
                        if iteration < max_iter:
                            logger.warning(
                                "SAD scene readiness timed out at %d scenes; retrying same density",
                                num_scenes)
                            continue
                        self._save_incomplete_baseline(result, num_scenes)
                        raise
                    recovery_reason = "repeated_scene_readiness_timeouts"
                    recovery_failed_density = num_scenes
                    break
                self._save_incomplete_baseline(result, num_scenes)
                raise
            readiness_attempts = 0
            time.sleep(self.init_duration)
            logger.info("Collecting data for %ds …", self.stabilise_duration)
            start = datetime.now(timezone.utc)
            print(f"SWEEPING-START: {start.astimezone().isoformat()}")
            time.sleep(self.stabilise_duration)
            end = datetime.now(timezone.utc)
            duration = (end - start).total_seconds()

            stats, counts = _collect_latency_from_docker_logs(start, end)
            stats.update(_collect_latency_from_files(self.results_dir, start, end))
            latency = _extract_latency_value(stats, self.latency_metric)

            # Throughput: compare actual samples to expected
            actual_samples = int(stats.get("e2e_latency_count", 0))
            vlm_pairs = stats["vlm_pair_count"]
            complete = (latency > 0 and vlm_pairs >= 1
                        and actual_samples >= self.min_ba_samples
                        and set(counts) == ready_scenes)
            if complete and num_scenes == 1:
                baseline_rate = actual_samples / duration
            expected = num_scenes * baseline_rate * duration if baseline_rate else 0
            expected_samples = round(expected)
            throughput_ratio = actual_samples / expected_samples if expected_samples else 0.0
            samples_per_scene = actual_samples / num_scenes if num_scenes > 0 else 0

            it_result = IterationResult(
                num_scenes=num_scenes,
                latency_ms=latency,
                latency_details=stats,
                memory_percent=psutil.virtual_memory().percent,
                cpu_percent=psutil.cpu_percent(interval=1),
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                actual_samples=actual_samples,
                expected_samples=expected_samples,
                throughput_ratio=throughput_ratio,
                samples_per_scene=samples_per_scene,
                scene_counts=dict(counts),
                measurement_seconds=duration,
            )
            result.evidence.append(it_result)
            selected[num_scenes] = it_result
            result.iterations = list(selected.values())

            self._print_iteration(it_result)
            print(f"SWEEPING-STOP: {end.astimezone().isoformat()}")

            # Insufficient data: retry the same scene count (don't advance).
            if not complete:
                print(f"  ⚠ INSUFFICIENT DATA (e2e_samples={actual_samples}, "
                      f"min_ba={self.min_ba_samples}, vlm_pairs={vlm_pairs}, "
                      "min_vlm=1) – retrying same scene count")
                incomplete_attempts += 1
                logger.warning("Incomplete SAD window: VLM latency=%s, ready=%s measured=%s",
                               latency, ready_scenes, counts)
                if incomplete_attempts >= self.INCOMPLETE_RETRY_LIMIT:
                    if best is not None and num_scenes > best.num_scenes:
                        recovery_reason = "incomplete_measurement_retry_limit"
                        recovery_failed_density = num_scenes
                        break
                    self._save_incomplete_baseline(result, num_scenes)
                    raise RuntimeError("SAD inconclusive: no complete measurement before retry limit")
                if iteration == max_iter:
                    self._save_incomplete_baseline(result, num_scenes)
                    raise RuntimeError("SAD inconclusive: no complete measurement before iteration limit")
                continue
            incomplete_attempts = 0

            # Pass/fail: latency must be within threshold AND throughput must be healthy.
            latency_ok = latency > 0 and latency <= self.target_latency_ms
            # Only enforce throughput gate when a baseline has been established.
            throughput_ok = baseline_rate is None or throughput_ratio >= self.min_throughput_ratio

            if latency_ok and throughput_ok:
                it_result.passed = True
                best = it_result
                passing_densities.add(num_scenes)
                print(f"  ✓ PASSED  (latency={latency:.0f}ms, throughput={throughput_ratio:.0%})")
            elif not latency_ok:
                it_result.passed = False
                print(f"  ✗ FAILED  (latency {latency:.0f}ms > {self.target_latency_ms:.0f}ms)")
                break
            else:
                it_result.passed = False
                print(f"  ✗ FAILED  (throughput {throughput_ratio:.0%} < "
                      f"min {self.min_throughput_ratio:.0%})")
                break

            num_scenes += self.scene_increment

        if recovery_reason is not None:
            best = self._recover(
                result, selected, passing_densities, baseline_rate,
                recovery_reason, recovery_failed_density)

        result.iterations = list(selected.values())
        result.best_iteration = best
        result.max_scenes = best.num_scenes if best else 0
        result.met_target = best is not None

        self._export(result)
        self._print_summary(result)
        return result

    def _recover(self, result, selected, passing_densities, baseline_rate,
                 reason, failed_density):
        """Confirm the highest previously passing density after an inconclusive scale-up."""
        result.recovery_reason = reason
        result.recovery_failed_density = failed_density
        result.performance_limit_established = False
        logger.warning("Starting SAD recovery: reason=%s failed_density=%d",
                       reason, failed_density)

        for density in sorted(passing_densities, reverse=True):
            consecutive = 0
            for attempt in range(1, self.RECOVERY_ATTEMPT_LIMIT + 1):
                if not self._memory_safe():
                    raise RuntimeError("Unsafe memory level during SAD recovery")

                _clean_metrics(self.results_dir)
                _scale_pipeline_services(self.app_dir, density)
                try:
                    ready_scenes = _wait_for_scenes(density)
                except TimeoutError:
                    consecutive = 0
                    logger.warning("Recovery readiness failed at %d scenes (attempt %d/%d)",
                                   density, attempt, self.RECOVERY_ATTEMPT_LIMIT)
                    continue

                time.sleep(self.init_duration)
                logger.info("Collecting recovery data for %ds …", self.stabilise_duration)
                start = datetime.now(timezone.utc)
                print(f"SWEEPING-START: {start.astimezone().isoformat()}")
                time.sleep(self.stabilise_duration)
                end = datetime.now(timezone.utc)
                duration = (end - start).total_seconds()
                stats, counts = _collect_latency_from_docker_logs(start, end)
                stats.update(_collect_latency_from_files(self.results_dir, start, end))
                latency = _extract_latency_value(stats, self.latency_metric)
                actual_samples = int(stats.get("e2e_latency_count", 0))
                vlm_pairs = stats["vlm_pair_count"]
                complete = (latency > 0 and vlm_pairs >= 1
                            and actual_samples >= self.min_ba_samples
                            and set(counts) == ready_scenes)
                expected = density * baseline_rate * duration if baseline_rate else 0
                expected_samples = round(expected)
                throughput_ratio = actual_samples / expected_samples if expected_samples else 0.0
                window = IterationResult(
                    num_scenes=density, latency_ms=latency, latency_details=stats,
                    memory_percent=psutil.virtual_memory().percent,
                    cpu_percent=psutil.cpu_percent(interval=1),
                    timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    actual_samples=actual_samples, expected_samples=expected_samples,
                    throughput_ratio=throughput_ratio,
                    samples_per_scene=actual_samples / density,
                    scene_counts=dict(counts), measurement_seconds=duration)
                latency_ok = latency > 0 and latency <= self.target_latency_ms
                throughput_ok = baseline_rate is None or throughput_ratio >= self.min_throughput_ratio
                window.passed = complete and latency_ok and throughput_ok
                result.evidence.append(window)
                selected[density] = window
                self._print_iteration(window)
                print(f"SWEEPING-STOP: {end.astimezone().isoformat()}")

                if window.passed:
                    consecutive += 1
                    print(f"  ✓ RECOVERY PASS {consecutive}/{self.RECOVERY_PASS_WINDOWS}")
                    if consecutive == self.RECOVERY_PASS_WINDOWS:
                        result.recovery_confirmed_density = density
                        logger.warning(
                            "SAD recovery confirmed density=%d; failed_density=%d reason=%s",
                            density, failed_density, reason)
                        print("Recovery: CONFIRMED")
                        return window
                else:
                    consecutive = 0
                    logger.warning(
                        "Recovery window failed at %d scenes: complete=%s latency_ok=%s "
                        "throughput_ok=%s", density, complete, latency_ok, throughput_ok)

        self._save_recovery_failure(result, selected)
        raise RuntimeError(
            f"SAD recovery inconclusive: could not confirm below failed density {failed_density}")

    # ---- internal ---------------------------------------------------------

    def _memory_safe(self) -> bool:
        mem = psutil.virtual_memory()
        if mem.percent > self.MEMORY_SAFETY_PERCENT:
            logger.warning("Memory at %.1f%% (threshold %d%%)",
                           mem.percent, self.MEMORY_SAFETY_PERCENT)
            return False
        return True

    # ---- output -----------------------------------------------------------

    def _save_incomplete_baseline(self, result: StreamDensityResult, scenes: int) -> None:
        if not result.iterations or result.iterations[0].num_scenes != 1:
            return
        path = Path(self.results_dir) / f"sad_incomplete_{time.time_ns()}.json"
        with path.open("x") as output:
            json.dump({"status": "inconclusive", "attempted_scenes": scenes,
                       "target_latency_ms": result.target_latency_ms,
                       "baseline": asdict(result.iterations[0])}, output, indent=2)
        logger.warning("Incomplete SAD scaling; diagnostic baseline only: %s", path)

    def _save_recovery_failure(self, result: StreamDensityResult, selected) -> None:
        """Retain all recovery evidence without publishing an unconfirmed KPI."""
        path = Path(self.results_dir) / f"sad_incomplete_{time.time_ns()}.json"
        with path.open("x") as output:
            json.dump({
                "status": "recovery_inconclusive",
                "recovery_reason": result.recovery_reason,
                "failed_density": result.recovery_failed_density,
                "confirmed_density": None,
                "performance_limit_established": False,
                "selected_windows": [asdict(window) for window in selected.values()],
                "evidence": [asdict(window) for window in result.evidence],
            }, output, indent=2)
        logger.warning("SAD recovery evidence retained: %s", path)

    def _print_header(self) -> None:
        print("=" * 70)
        print("SAD Stream Density – Scene-Based Latency Scaling")
        print("=" * 70)
        print(f"  Target Latency:    {self.target_latency_ms:.0f}ms")
        print(f"  Latency Metric:    {self.latency_metric}")
        print(f"  Scene Increment:   +{self.scene_increment}")
        print(f"  Init Duration:     {self.init_duration}s")
        print(f"  Measurement:       {self.stabilise_duration}s")
        print(f"  Results Dir:       {self.results_dir}")
        print(f"  Single-run Mode:   {self.single_run}")
        print("=" * 70)

    def _print_iteration(self, it: IterationResult) -> None:
        print(f"\n  Scenes:   {it.num_scenes}")
        pairs = it.latency_details["vlm_pair_count"]
        print(f"  Latency Source: {'VLM application metrics' if pairs else 'unavailable'}")
        if 0 < pairs < 3:
            logger.warning("Limited SAD latency evidence: %d complete VLM pair(s)", pairs)
        print(f"  Latency:  {it.latency_ms:.0f}ms")
        print(f"  Throughput: {it.actual_samples}/{it.expected_samples} samples "
              f"({it.throughput_ratio:.0%}, {it.samples_per_scene:.1f}/scene)")
        print(f"  Memory:   {it.memory_percent:.1f}%")
        print(f"  CPU:      {it.cpu_percent:.1f}%")
        if it.latency_details:
            for k, v in it.latency_details.items():
                print(f"    {k}: {v:.2f}")

    def _print_summary(self, result: StreamDensityResult) -> None:
        print("\n" + "=" * 70)
        print("STREAM DENSITY RESULTS")
        print("=" * 70)
        print(f"  Target Latency:  {result.target_latency_ms:.0f}ms")
        print(f"  Max Scenes:      {result.max_scenes}")
        print(f"  Met Target:      {'Yes' if result.met_target else 'No'}")
        if result.recovery_confirmed_density is not None:
            print(f"  Recovery:        Confirmed ({result.recovery_reason})")
            print(f"  Failed Density:  {result.recovery_failed_density}")
            print("  Established Limit: No")
        if result.best_iteration:
            print(f"  Best Latency:    {result.best_iteration.latency_ms:.0f}ms "
                  f"@ {result.best_iteration.num_scenes} scene(s)")
        print()
        print(f"{'Scenes':<10}{'Latency':<12}{'Throughput':<14}{'Mem %':<10}{'CPU %':<10}{'Status':<10}")
        print("-" * 66)
        for it in result.iterations:
            status = "✓ PASS" if it.passed else "✗ FAIL"
            tp = f"{it.throughput_ratio:.0%}"
            print(f"{it.num_scenes:<10}{it.latency_ms:<12.0f}{tp:<14}"
                  f"{it.memory_percent:<10.1f}{it.cpu_percent:<10.1f}{status}")
        print("=" * 70)

    def _export(self, result: StreamDensityResult) -> None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        # JSON
        json_path = os.path.join(self.results_dir, f"swlp_stream_density_{ts}.json")
        data = {
            "target_latency_ms": result.target_latency_ms,
            "max_scenes": result.max_scenes,
            "met_target": result.met_target,
            "iterations": [
                {
                    "num_scenes": it.num_scenes,
                    "latency_ms": round(it.latency_ms, 2),
                    "latency_source": "VLM application metrics",
                    "passed": it.passed,
                    "memory_percent": round(it.memory_percent, 1),
                    "cpu_percent": round(it.cpu_percent, 1),
                    "timestamp": it.timestamp,
                    "throughput_ratio": round(it.throughput_ratio, 3),
                    "actual_samples": it.actual_samples,
                    "expected_samples": it.expected_samples,
                    "samples_per_scene": round(it.samples_per_scene, 1),
                    "scene_counts": it.scene_counts,
                    "measurement_seconds": it.measurement_seconds,
                    "latency_details": {
                        k: round(v, 2) if isinstance(v, float) else v
                        for k, v in it.latency_details.items()
                    },
                }
                for it in result.iterations
            ],
        }
        if result.recovery_reason is not None:
            data["performance_limit_established"] = result.performance_limit_established
            data["recovery_reason"] = result.recovery_reason
            data["failed_density"] = result.recovery_failed_density
            data["confirmed_density"] = result.recovery_confirmed_density
            data["recovery"] = {
                "reason": result.recovery_reason,
                "failed_density": result.recovery_failed_density,
                "confirmed_density": result.recovery_confirmed_density,
                "performance_limit_established": False,
            }
            data["recovery_evidence"] = [
                {
                    "num_scenes": it.num_scenes,
                    "latency_ms": round(it.latency_ms, 2),
                    "passed": it.passed,
                    "actual_samples": it.actual_samples,
                    "expected_samples": it.expected_samples,
                    "throughput_ratio": round(it.throughput_ratio, 3),
                    "scene_counts": it.scene_counts,
                    "measurement_seconds": it.measurement_seconds,
                    "latency_details": {
                        k: round(v, 2) if isinstance(v, float) else v
                        for k, v in it.latency_details.items()
                    },
                }
                for it in result.evidence
            ]
        if result.best_iteration:
            data["best_iteration"] = {
                "num_scenes": result.best_iteration.num_scenes,
                "latency_ms": round(result.best_iteration.latency_ms, 2),
            }
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\nJSON results: {json_path}")

        # CSV
        csv_path = os.path.join(self.results_dir, f"swlp_stream_density_{ts}.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scenes", "latency_ms", "throughput_ratio", "actual_samples",
                        "expected_samples", "samples_per_scene", "passed", "memory_pct", "cpu_pct"])
            for it in result.iterations:
                w.writerow([it.num_scenes, f"{it.latency_ms:.0f}",
                            f"{it.throughput_ratio:.3f}", it.actual_samples,
                            it.expected_samples, f"{it.samples_per_scene:.1f}",
                            it.passed, f"{it.memory_percent:.1f}",
                            f"{it.cpu_percent:.1f}"])
        print(f"CSV results:  {csv_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_run(args) -> None:
    app_dir = args.app_dir
    # Default results_dir to <app_dir>/results if not explicitly set
    results_dir = args.results_dir
    if results_dir == "./results":
        results_dir = os.path.join(app_dir, "results")
    tester = SADStreamDensity(
        app_dir=app_dir,
        target_latency_ms=args.target_latency_ms,
        latency_metric=args.latency_metric,
        scene_increment=args.scene_increment,
        init_duration=args.init_duration,
        stabilise_duration=args.stabilise_duration,
        results_dir=results_dir,
        max_iterations=args.max_iterations,
        single_run=args.single_run,
        single_run_scenes=args.scenes,
        min_throughput_ratio=args.min_throughput_ratio,
    )
    result = tester.run()
    sys.exit(0 if result.met_target else 1)


def cmd_generate(args) -> None:
    app_dir = args.app_dir
    num = args.scenes
    _set_stream_density(app_dir, num)
    _generate_cameras_override(app_dir, num)
    _reinit_env(app_dir)
    _generate_dlstreamer_config(app_dir, num)
    print(f"Generated overrides for {num} scene(s).  Run 'make demo' to start.")


def cmd_clean(args) -> None:
    app_dir = args.app_dir
    # Restore zone_config.json from backup
    bak = _zone_config_path(app_dir).with_suffix(".json.bak")
    if bak.exists():
        shutil.copy2(bak, _zone_config_path(app_dir))
        bak.unlink()
        logger.info("Restored %s from backup", _zone_config_path(app_dir))
    else:
        # No backup means nothing was scaled; never create one here or touch an unscaled file.
        cfg = _read_zone_config(app_dir)
        if cfg.get("stream_density", 1) != 1:
            cfg["stream_density"] = 1
            _zone_config_path(app_dir).write_text(json.dumps(cfg, indent=2))
            logger.info("Reset stream_density to 1 in %s", _zone_config_path(app_dir))
    # Remove cameras override
    _clean_cameras_override(app_dir)
    # Re-run init to render single-pipeline config
    _reinit_env(app_dir)
    # Restore single-pipeline DLStreamer config (reads rendered output)
    _generate_dlstreamer_config(app_dir, 1)
    print("Cleaned up – stream_density reset to 1.")


def cmd_down(args) -> None:
    app_dir = args.app_dir
    _docker_compose(app_dir, "down -t 30 --volumes --remove-orphans")
    cmd_clean(args)


def main() -> None:
    target_latency = _env_float("TARGET_LATENCY_MS", 30000)
    latency_metric = _env_str("LATENCY_METRIC", "avg")
    scene_increment = _env_int("SCENE_INCREMENT", 1)
    init_duration = _env_int("INIT_DURATION", 90)
    stabilise_duration = _env_int("STABILISE_DURATION", 30)
    results_dir = _env_str("RESULTS_DIR", "./results")
    max_iterations = _env_int("MAX_ITERATIONS", 50)

    parser = argparse.ArgumentParser(
        description="SAD Stream Density Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- run ---
    p_run = sub.add_parser("run", help="Run stream-density loop")
    p_run.add_argument("app_dir", help="Path to suspicious-activity-detection/")
    p_run.add_argument("--target_latency_ms", type=float, default=target_latency)
    p_run.add_argument("--latency_metric", choices=["avg", "max"], default=latency_metric)
    p_run.add_argument("--scene_increment", type=int, default=scene_increment)
    p_run.add_argument("--init_duration", type=int, default=init_duration)
    p_run.add_argument("--stabilise_duration", type=int, default=stabilise_duration)
    p_run.add_argument("--results_dir", default=results_dir)
    p_run.add_argument("--max_iterations", type=int, default=max_iterations)
    p_run.add_argument("--min_throughput_ratio", type=float,
                       default=float(os.environ.get("BENCHMARK_MIN_THROUGHPUT_RATIO", "0.5")),
                       help="Min ratio of actual/expected BA samples (0-1)")
    p_run.add_argument("--single_run", action="store_true",
                       help="Run once with --scenes scenes (benchmark mode)")
    p_run.add_argument("--scenes", type=int, default=1,
                       help="Number of scenes for single-run mode")
    p_run.set_defaults(func=cmd_run)

    # --- generate ---
    p_gen = sub.add_parser("generate", help="Generate overrides for N scenes")
    p_gen.add_argument("app_dir")
    p_gen.add_argument("--scenes", type=int, default=1)
    p_gen.set_defaults(func=cmd_generate)

    # --- clean ---
    p_clean = sub.add_parser("clean", help="Revert to single scene")
    p_clean.add_argument("app_dir")
    p_clean.set_defaults(func=cmd_clean)

    # --- down ---
    p_down = sub.add_parser("down", help="Stop all services and clean up")
    p_down.add_argument("app_dir")
    p_down.set_defaults(func=cmd_down)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
