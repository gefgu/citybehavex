"""Web launch: config generation, job lifecycle and API guards (fake CLI, no models)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web" / "backend"))

from app import jobs  # noqa: E402

TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "web" / "templates"

FAKE_CLI = """
import sys, time
step = sys.argv[1]
print("step", step, flush=True)
behaviour = open(sys.argv[0] + ".mode").read()
if behaviour.startswith("counts-") and step == "simulate":
    # Like a run that downloaded r9 counts and was stopped while writing r10.
    from pathlib import Path
    import pandas as pd
    run = Path("data/web") / Path(sys.argv[3]).stem.removeprefix("web_")
    prefix = "agent_profiles_overture_buildings_h3r"
    pd.DataFrame({"h3_cell": ["a"], "building_count": [1]}).to_parquet(run / (prefix + "9.parquet"))
    (run / (prefix + "10.parquet")).write_bytes(b"PAR1 half written")
    print("counts written", flush=True)
    if behaviour == "counts-fail":
        sys.exit(3)
    time.sleep(60)
if behaviour == "sleep":
    time.sleep(60)
if behaviour == "fail-" + step:
    print("boom", flush=True)
    sys.exit(3)
"""


def _spec(**changes):
    values = dict(
        name="demo",
        template="default",
        min_lon=2.30,
        min_lat=48.84,
        max_lon=2.36,
        max_lat=48.88,
        city_profile="Central Paris",
        agents=20,
        days=2,
        seed=7,
    )
    values.update(changes)
    return jobs.RunSpec(**values)


@pytest.fixture
def manager(tmp_path):
    fake = tmp_path / "fake_cli.py"
    fake.write_text(FAKE_CLI)
    (tmp_path / "fake_cli.py.mode").write_text("ok")
    (tmp_path / "configs").mkdir()
    m = jobs.JobManager(
        root=tmp_path,
        templates_dir=TEMPLATE_DIR,
        command=[sys.executable, str(fake)],
    )
    m.mode = lambda value: (tmp_path / "fake_cli.py.mode").write_text(value)
    yield m
    m.shutdown()


def _wait(manager, name, states=("done", "failed", "cancelled")):
    deadline = time.time() + 20
    while time.time() < deadline:
        job = manager.get(name)
        if job["status"] in states:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job stuck: {manager.get(name)}")


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "../etc"},
        {"name": "A B"},
        {"template": "../../configs/x"},
        {"min_lon": 2.4},
        {"max_lon": 9.0},
        {"agents": 0},
        {"days": 1000},
        {"tessellation_path": "/etc/passwd"},
    ],
)
def test_spec_rejects_unsafe_or_out_of_range_values(bad):
    with pytest.raises(ValidationError):
        _spec(**bad)


def test_config_keeps_every_output_inside_the_run_folder(manager, tmp_path):
    manager.create(_spec())
    cfg = yaml.safe_load((tmp_path / "configs" / "web_demo.yaml").read_text())
    run = "data/web/demo/"
    for key in ("path", "output"):
        assert cfg["tessellation"][key].startswith("data/web/_maps/")
    assert cfg["road_network"]["nodes_output"].startswith("data/web/_maps/")
    for section, key in [
        ("simulation", "output"),
        ("road_network", "snap_output"),
        ("rail_network", "snap_output"),
        ("llm", "cache_dir"),
        ("embedding", "cache_path"),
        ("schedule", "alignment_cache_path"),
        ("activities", "alignment_cache_path"),
        ("profiles", "output"),
    ]:
        assert cfg[section][key].startswith(run), (section, key, cfg[section][key])
    assert cfg["tessellation"]["path"] == cfg["tessellation"]["output"]
    assert "profiles_path" not in cfg["profiles"]
    assert cfg["simulation"]["agents"] == 20 and cfg["simulation"]["random_state"] == 7
    assert cfg["tessellation"]["max_lon"] == 2.36
    assert cfg["diaries"]["city_profile"] == "Central Paris"
    assert cfg["comparison"] == {"label": "demo"}


def test_endpoints_come_from_the_server_environment(manager, tmp_path, monkeypatch):
    monkeypatch.setenv("CITYBEHAVEX_LLM_URL", "http://127.0.0.1:9001")
    monkeypatch.setenv("CITYBEHAVEX_LLM_MODEL", "my-model")
    monkeypatch.setenv("CITYBEHAVEX_ALIGNER_URL", "http://127.0.0.1:9002")
    manager.create(_spec())
    cfg = yaml.safe_load((tmp_path / "configs" / "web_demo.yaml").read_text())
    assert cfg["llm"]["base_url"] == "http://127.0.0.1:9001" and cfg["llm"]["model"] == "my-model"
    assert cfg["embedding"]["base_url"] == "http://127.0.0.1:9002"
    assert cfg["profiles"]["ownership_alignment_base_url"] == "http://127.0.0.1:9002"


def test_runs_tessellate_then_simulate_and_logs(manager):
    manager.create(_spec())
    job = _wait(manager, "demo")
    assert job["status"] == "done", job
    log = manager.log_tail("demo")
    assert log.index("step tessellate") < log.index("step simulate")
    assert "step report" not in log


def test_failed_step_stops_the_job(manager):
    manager.mode("fail-tessellate")
    manager.create(_spec())
    job = _wait(manager, "demo")
    assert job["status"] == "failed" and job["step"] == "tessellate"
    assert "step simulate" not in manager.log_tail("demo")


def test_one_job_at_a_time_cancel_and_no_overwrite(manager):
    manager.mode("sleep")
    manager.create(_spec())
    with pytest.raises(jobs.JobConflict):
        manager.create(_spec(name="other"))
    manager.cancel("demo")
    assert _wait(manager, "demo")["status"] == "cancelled"
    with pytest.raises(jobs.JobConflict):
        manager.create(_spec())


def test_job_left_running_by_a_dead_server_shows_as_interrupted(manager, tmp_path):
    run = tmp_path / "data" / "web" / "old"
    run.mkdir(parents=True)
    (run / "job.json").write_text('{"name": "old", "status": "running", "created": 1}')
    assert manager.get("old")["status"] == "interrupted"


def test_api_rejects_foreign_hosts_and_non_json_posts(manager, monkeypatch):
    from fastapi.testclient import TestClient

    from app.api import jobs as api
    from app.main import create_app

    monkeypatch.setattr(api, "manager", manager)
    client = TestClient(create_app(), base_url="http://127.0.0.1:8000")
    body = _spec().model_dump()

    assert client.post("/api/jobs", json=body, headers={"host": "evil.example"}).status_code == 403
    text = client.post("/api/jobs", content="{}", headers={"content-type": "text/plain"})
    assert text.status_code == 415
    assert client.post("/api/jobs/demo/cancel").status_code == 415

    created = client.post("/api/jobs", json=body)
    assert created.status_code == 200, created.text
    _wait(manager, "demo")
    assert client.get("/api/jobs/demo").json()["data"]["status"] == "done"
    assert client.get("/api/jobs").json()["data"][0]["name"] == "demo"
    assert client.get("/api/jobs/templates").json()["data"][0]["id"] == "default"
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.post("/api/jobs", json=body).status_code == 409


def test_dangling_data_link_gives_a_clear_error(manager, tmp_path):
    (tmp_path / "data").symlink_to(tmp_path / "nowhere" / "disk")
    with pytest.raises(jobs.StorageError, match="data"):
        manager.create(_spec())
    assert not (tmp_path / "configs" / "web_demo.yaml").exists()


def test_runs_over_the_same_area_share_the_built_map(manager, tmp_path):
    manager.create(_spec())
    _wait(manager, "demo")
    first = yaml.safe_load((tmp_path / "configs" / "web_demo.yaml").read_text())
    maps = (tmp_path / first["tessellation"]["path"]).parent
    (maps / "tessellation.parquet").write_text("built")
    (maps / "buildings_h3r9.parquet").write_text("buildings")

    manager.create(_spec(name="again", seed=8))
    _wait(manager, "again")
    assert "step tessellate" not in manager.log_tail("again")
    copied = tmp_path / "data/web/again/agent_profiles_overture_buildings_h3r9.parquet"
    assert copied.read_text() == "buildings"

    manager.create(_spec(name="elsewhere", max_lon=2.37))
    _wait(manager, "elsewhere")
    assert "step tessellate" in manager.log_tail("elsewhere")


@pytest.mark.parametrize("behaviour, status", [("counts-fail", "failed"), ("counts-sleep", "cancelled")])
def test_unfinished_run_keeps_complete_building_counts(manager, tmp_path, behaviour, status):
    manager.mode(behaviour)
    manager.create(_spec())
    if status == "cancelled":
        deadline = time.time() + 20
        while "counts written" not in manager.log_tail("demo"):
            assert time.time() < deadline
            time.sleep(0.05)
        manager.cancel("demo")
    assert _wait(manager, "demo")["status"] == status
    cfg = yaml.safe_load((tmp_path / "configs" / "web_demo.yaml").read_text())
    maps = (tmp_path / cfg["tessellation"]["path"]).parent
    assert sorted(p.name for p in maps.glob("buildings_*")) == ["buildings_h3r9.parquet"]


def test_half_built_map_is_not_reused(manager, tmp_path):
    manager.mode("fail-tessellate")
    manager.create(_spec())
    _wait(manager, "demo")
    cfg = yaml.safe_load((tmp_path / "configs" / "web_demo.yaml").read_text())
    assert not (tmp_path / cfg["tessellation"]["path"]).exists()
