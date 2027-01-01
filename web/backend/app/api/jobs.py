"""Endpoints that launch and follow simulation jobs.

They start processes, so they only answer requests addressed to this machine,
and state-changing calls must be JSON (which a foreign web page cannot send
without a CORS preflight that this app refuses).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from ..jobs import JobConflict, JobManager, RunSpec, StorageError
from ..models import ApiResponseWrapper

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
manager = JobManager()


def _local_only(request: Request) -> None:
    if request.url.hostname not in _LOCAL_HOSTS:
        raise HTTPException(status_code=403, detail="simulation jobs are only available on localhost")
    if request.method == "POST" and not request.headers.get("content-type", "").startswith("application/json"):
        raise HTTPException(status_code=415, detail="send JSON")


router = APIRouter(tags=["jobs"], dependencies=[Depends(_local_only)])


def _job_or_404(name: str) -> dict[str, Any]:
    job = manager.get(name) if name.replace("-", "").replace("_", "").isalnum() else None
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job {name!r}")
    return job


@router.get("/jobs/templates")
def get_templates() -> ApiResponseWrapper[list[dict[str, Any]]]:
    return ApiResponseWrapper(data=manager.templates())


@router.get("/jobs/preflight")
def get_preflight(template: str) -> ApiResponseWrapper[list[dict[str, Any]]]:
    if template not in {t["id"] for t in manager.templates()}:
        raise HTTPException(status_code=404, detail=f"unknown template {template!r}")
    return ApiResponseWrapper(data=manager.preflight(template))


@router.get("/jobs")
def get_jobs() -> ApiResponseWrapper[list[dict[str, Any]]]:
    return ApiResponseWrapper(data=manager.list())


@router.post("/jobs")
def post_job(spec: RunSpec) -> ApiResponseWrapper[dict[str, Any]]:
    try:
        return ApiResponseWrapper(data=manager.create(spec))
    except JobConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except StorageError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/jobs/{name}")
def get_job(name: str) -> ApiResponseWrapper[dict[str, Any]]:
    job = _job_or_404(name)
    return ApiResponseWrapper(data={**job, "log": manager.log_tail(name)})


@router.post("/jobs/{name}/cancel")
def cancel_job(name: str) -> ApiResponseWrapper[dict[str, Any]]:
    _job_or_404(name)
    try:
        manager.cancel(name)
    except JobConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return ApiResponseWrapper(data=_job_or_404(name))
