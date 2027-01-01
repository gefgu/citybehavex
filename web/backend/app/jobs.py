"""Launch simulations from the web UI.

A job writes ``configs/web_<name>.yaml`` from a template in ``web/templates``,
then runs the CLI steps (``tessellate``, ``simulate``) in a subprocess. All
outputs go to ``data/web/<name>/``, so the finished run is listed as an ordinary
experiment. Jobs run one at a time.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from citybehavex.config.root import CityBehavExConfig

from .config import REPO_ROOT

NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,39}$"
MAX_BBOX_DEGREES = 2.0
_LOG_TAIL_BYTES = 8000
_ACTIVE = ("queued", "running")


class JobConflict(Exception):
    """Another job is running, or the name is already taken."""


class StorageError(Exception):
    """The data folder cannot be written."""


class RunSpec(BaseModel):
    """What the browser may choose. Paths, commands and endpoints are not accepted."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=NAME_PATTERN)
    template: str = Field(pattern=NAME_PATTERN)
    min_lon: float = Field(ge=-180, le=180)
    min_lat: float = Field(ge=-85, le=85)
    max_lon: float = Field(ge=-180, le=180)
    max_lat: float = Field(ge=-85, le=85)
    city_profile: str = Field(min_length=1, max_length=1000)
    agents: int = Field(ge=1, le=100_000)
    days: int = Field(ge=1, le=90)
    seed: int = Field(ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _check_bbox(self) -> "RunSpec":
        for low, high in ((self.min_lon, self.max_lon), (self.min_lat, self.max_lat)):
            if not 0 < high - low <= MAX_BBOX_DEGREES:
                raise ValueError(f"bounding box sides must be between 0 and {MAX_BBOX_DEGREES} degrees")
        return self


def map_folder(spec: RunSpec, release: str) -> str:
    """Folder shared by every run over the same area and Overture release."""
    area = json.dumps([spec.min_lon, spec.min_lat, spec.max_lon, spec.max_lat, release])
    return f"data/web/_maps/{hashlib.sha1(area.encode()).hexdigest()[:12]}"


def build_config(spec: RunSpec, template: dict[str, Any]) -> dict[str, Any]:
    """Return the run's config: the template with the user's choices and private paths."""
    cfg = json.loads(json.dumps(template))  # deep copy
    run = f"data/web/{spec.name}"

    def put(section: str, **values: Any) -> None:
        cfg.setdefault(section, {}).update(values)

    bbox = {k: getattr(spec, k) for k in ("min_lon", "min_lat", "max_lon", "max_lat")}
    maps = map_folder(spec, cfg["tessellation"]["overture_release"])
    tessellation = f"{maps}/tessellation.parquet"
    put("tessellation", path=tessellation, output=tessellation, **bbox)
    put(
        "simulation",
        agents=spec.agents,
        days=spec.days,
        random_state=spec.seed,
        output=f"{run}/trajectories.parquet",
    )
    for key in bbox:
        cfg["simulation"].pop(key, None)
    for network in ("road", "rail"):
        put(
            f"{network}_network",
            nodes_output=f"{maps}/{network}_nodes.parquet",
            edges_output=f"{maps}/{network}_edges.parquet",
            snap_output=f"{run}/{network}_snap.parquet",
        )
    put("llm", cache_dir=f"{run}/llm", validated_diaries_path=f"{run}/llm/validated_diaries.json")
    put("embedding", cache_dir=f"{run}/llm", cache_path=f"{run}/llm/diary_embeddings.npz")
    put("schedule", alignment_cache_path=f"{run}/llm/schedule_scores.npz")
    put("activities", alignment_cache_path=f"{run}/llm/activity_scores.npz")

    put("diaries", city_profile=spec.city_profile)
    for key in ("city_profile_weekday", "city_profile_weekend", "special_days", "schedule_guidance"):
        cfg["diaries"].pop(key, None)

    profiles = cfg.setdefault("profiles", {})
    for key in (
        "profiles_path",
        "home_anchors_path",
        "home_anchors_output",
        "overture_building_features_path",
        "overture_building_features_output",
    ):
        profiles.pop(key, None)
    put(
        "profiles",
        output=f"{run}/agent_profiles.parquet",
        ownership_alignment_cache_path=f"{run}/llm/ownership_scores.npz",
        coherence_alignment_cache_path=f"{run}/llm/coherence_scores.npz",
    )
    cfg["comparison"] = {"label": spec.name}

    llm_url = os.environ.get("CITYBEHAVEX_LLM_URL")
    llm_model = os.environ.get("CITYBEHAVEX_LLM_MODEL")
    aligner_url = os.environ.get("CITYBEHAVEX_ALIGNER_URL")
    if llm_url:
        put("llm", base_url=llm_url)
    if llm_model:
        put("llm", model=llm_model)
    if aligner_url:
        put("embedding", base_url=aligner_url)
        put("schedule", alignment_base_url=aligner_url)
        put("activities", alignment_base_url=aligner_url)
        put(
            "profiles",
            ownership_alignment_base_url=aligner_url,
            coherence_alignment_base_url=aligner_url,
        )
    CityBehavExConfig.model_validate(cfg)
    return cfg


def _get(url: str) -> Optional[str]:
    try:
        with urllib.request.urlopen(url, timeout=3) as response:  # noqa: S310 - server-configured URL
            return response.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return None


def _is_complete_parquet(path: Path) -> bool:
    """False for a file cut off mid-write: Parquet's footer is written last."""
    try:
        pq.read_metadata(path)
    except (OSError, pa.ArrowException):
        return False
    return True


class JobManager:
    def __init__(
        self,
        root: Path = REPO_ROOT,
        templates_dir: Optional[Path] = None,
        command: Optional[list[str]] = None,
    ) -> None:
        self.root = Path(root)
        self.templates_dir = Path(templates_dir or self.root / "web" / "templates")
        self.command = command or [sys.executable, "-u", "-m", "citybehavex.cli"]
        self.runs_dir = self.root / "data" / "web"
        self._lock = threading.Lock()
        self._active: Optional[str] = None
        self._process: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._cancelled = False

    # -- templates -----------------------------------------------------------
    def _template(self, name: str) -> dict[str, Any]:
        path = self.templates_dir / f"{name}.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"unknown template {name!r}")
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    def templates(self) -> list[dict[str, Any]]:
        out = []
        for path in sorted(self.templates_dir.glob("*.yaml")):
            cfg = self._template(path.stem)
            tess, sim = cfg["tessellation"], cfg["simulation"]
            out.append(
                {
                    "id": path.stem,
                    "defaults": {
                        **{k: tess[k] for k in ("min_lon", "min_lat", "max_lon", "max_lat")},
                        "city_profile": cfg["diaries"]["city_profile"],
                        "agents": sim["agents"],
                        "days": sim["days"],
                        "seed": sim.get("random_state", 42),
                    },
                }
            )
        return out

    def preflight(self, template: str) -> list[dict[str, Any]]:
        cfg = self._template(template)
        llm_url = os.environ.get("CITYBEHAVEX_LLM_URL") or cfg["llm"]["base_url"]
        model = os.environ.get("CITYBEHAVEX_LLM_MODEL") or cfg["llm"]["model"]
        aligner = os.environ.get("CITYBEHAVEX_ALIGNER_URL") or cfg["embedding"]["base_url"]
        models = _get(llm_url.rstrip("/") + "/v1/models")
        return [
            {"name": f"LLM server serving {model}", "ok": bool(models and f'"{model}"' in models), "url": llm_url},
            {"name": "Aligner server", "ok": _get(aligner.rstrip("/") + "/health") is not None, "url": aligner},
        ]

    # -- jobs ----------------------------------------------------------------
    def _state_path(self, name: str) -> Path:
        return self.runs_dir / name / "job.json"

    def _save(self, job: dict[str, Any]) -> None:
        path = self._state_path(job["name"])
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(job), encoding="utf-8")
        temporary.replace(path)

    def get(self, name: str) -> Optional[dict[str, Any]]:
        path = self._state_path(name)
        if not path.is_file():
            return None
        job = json.loads(path.read_text(encoding="utf-8"))
        if job["status"] in _ACTIVE and self._active != name:
            job["status"] = "interrupted"  # the server that ran it is gone
        return job

    def list(self) -> list[dict[str, Any]]:
        jobs = [self.get(p.parent.name) for p in self.runs_dir.glob("*/job.json")]
        return sorted((j for j in jobs if j), key=lambda j: j["created"], reverse=True)

    def log_tail(self, name: str) -> str:
        path = self.runs_dir / name / "job.log"
        if not path.is_file():
            return ""
        with path.open("rb") as handle:
            handle.seek(max(0, path.stat().st_size - _LOG_TAIL_BYTES))
            return handle.read().decode("utf-8", "replace")

    def _share_buildings(self, name: str, maps: Path, *, into_run: bool) -> None:
        """Copy the per-resolution building counts between the map folder and a run."""
        for resolution in (9, 10):
            shared = maps / f"buildings_h3r{resolution}.parquet"
            private = self.runs_dir / name / f"agent_profiles_overture_buildings_h3r{resolution}.parquet"
            source, target = (shared, private) if into_run else (private, shared)
            if source.is_file() and not target.exists() and (into_run or _is_complete_parquet(source)):
                partial = target.with_name(target.name + ".partial")
                shutil.copyfile(source, partial)
                partial.replace(target)

    def create(self, spec: RunSpec) -> dict[str, Any]:
        cfg = build_config(spec, self._template(spec.template))
        config_path = self.root / "configs" / f"web_{spec.name}.yaml"
        with self._lock:
            if self._active:
                raise JobConflict(f"job {self._active!r} is still running")
            run_dir = self.runs_dir / spec.name
            if run_dir.exists() or config_path.exists():
                raise JobConflict(f"a run named {spec.name!r} already exists")
            try:
                run_dir.mkdir(parents=True)
            except OSError as exc:
                data = self.root / "data"
                target = f" (a link to {os.readlink(data)})" if data.is_symlink() else ""
                raise StorageError(f"cannot write to {data}{target}; make it a writable folder") from exc
            (self.root / cfg["tessellation"]["path"]).parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            job = {
                "name": spec.name,
                "status": "queued",
                "step": None,
                "created": time.time(),
                "experiment_id": config_path.stem,
                "spec": spec.model_dump(),
            }
            self._active, self._cancelled = spec.name, False
            self._save(job)
            tessellation = self.root / cfg["tessellation"]["path"]
            self._thread = threading.Thread(
                target=self._run, args=(job, config_path, tessellation), daemon=True
            )
            self._thread.start()
        return job

    def _run(self, job: dict[str, Any], config_path: Path, tessellation: Path) -> None:
        status = "failed"
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        try:
            with (self.runs_dir / job["name"] / "job.log").open("ab") as log:
                steps = ["simulate"] if tessellation.is_file() else ["tessellate", "simulate"]
                if len(steps) == 1:
                    log.write(b"This area's map is already built; skipping tessellate.\n")
                    log.flush()
                for step in steps:
                    if step == "simulate":
                        self._share_buildings(job["name"], tessellation.parent, into_run=True)
                    with self._lock:
                        if self._cancelled:
                            break
                        job.update(status="running", step=step)
                        self._save(job)
                        self._process = subprocess.Popen(  # noqa: S603 - fixed command, validated config
                            [*self.command, step, "--config", str(config_path.relative_to(self.root))],
                            cwd=self.root,
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    if self._process.wait() != 0:
                        if step == "tessellate":
                            tessellation.unlink(missing_ok=True)
                        break
                else:
                    status = "done"
        except OSError as exc:
            job["error"] = str(exc)
        finally:
            # Failed and cancelled runs keep what they already downloaded.
            try:
                self._share_buildings(job["name"], tessellation.parent, into_run=False)
            except OSError as exc:
                job["error"] = str(exc)
            with self._lock:
                job["status"] = "cancelled" if self._cancelled else status
                self._save(job)
                self._active, self._process = None, None

    def cancel(self, name: str) -> None:
        """Stop the named job's own process group."""
        with self._lock:
            if self._active != name:
                raise JobConflict(f"job {name!r} is not running")
            self._cancelled = True
            if self._process and self._process.poll() is None:
                os.killpg(self._process.pid, signal.SIGTERM)

    def shutdown(self) -> None:
        if self._active:
            try:
                self.cancel(self._active)
            except (JobConflict, ProcessLookupError):
                pass
        if self._thread:
            self._thread.join(timeout=10)
