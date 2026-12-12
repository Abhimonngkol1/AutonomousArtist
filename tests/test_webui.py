"""Control panel: a real server on a free port, driven over HTTP."""

import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from conftest import write_offline_config

from studio.db import Database
from studio.sources.http import PublicAPIClient, SourceRequestError
from studio.webui.jobs import BusyError, JobRunner
from studio.webui.server import make_server


@pytest.fixture
def panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # The stub artist may pick seek or research; keep tests off the internet.
    def offline(*_args, **_kwargs):
        raise SourceRequestError("Network access is disabled in tests.")

    monkeypatch.setattr(PublicAPIClient, "get_bytes", offline)
    config_path = write_offline_config(tmp_path / "config.yaml")
    server = make_server(config_path, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = PanelClient(server.server_address[1], tmp_path)
    yield client
    server.app.loop.stop()
    server.app.loop.join(5)
    server.shutdown()
    server.server_close()


class PanelClient:
    def __init__(self, port: int, root: Path):
        self.port = port
        self.root = root
        self.base = f"http://127.0.0.1:{port}"

    def request(
        self, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None
    ) -> tuple[int, Any]:
        data = None if body is None else json.dumps(body).encode()
        all_headers = {"Content-Type": "application/json", "X-Studio-UI": "1"}
        all_headers.update(headers or {})
        request = urllib.request.Request(self.base + path, data=data, method=method, headers=all_headers)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
                status = response.status
                content_type = response.headers.get("Content-Type", "")
        except urllib.error.HTTPError as error:
            raw, status, content_type = error.read(), error.code, error.headers.get("Content-Type", "")
        if content_type.startswith("application/json"):
            return status, json.loads(raw)
        return status, raw

    def get(self, path: str) -> Any:
        status, data = self.request("GET", path)
        assert status == 200, data
        return data

    def post(self, path: str, body: Any = None) -> tuple[int, Any]:
        return self.request("POST", path, body if body is not None else {})

    def wait_for_job(self, timeout: float = 60) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            jobs = self.get("/api/job")
            if jobs["current"] is None and jobs["history"]:
                return jobs["history"][0]
            time.sleep(0.1)
        raise AssertionError("job did not finish")

    def run(self, action: str | None = None, params: dict | None = None, dry_run: bool = False) -> dict:
        status, body = self.post("/api/tick", {"action": action, "params": params, "dry_run": dry_run})
        assert status == 200, body
        job = self.wait_for_job()
        assert job["state"] == "done", job
        return job


def test_page_and_read_endpoints(panel: PanelClient) -> None:
    status, page = panel.request("GET", "/")
    assert status == 200 and b"Studio" in page
    status, script = panel.request("GET", "/static/app.js")
    assert status == 200 and b"textContent" in script

    state = panel.get("/api/status")
    assert state["energy"] == 100.0
    assert state["backends"]["llm"] == "stub"
    assert state["loop"]["running"] is False
    assert state["boredom"] == {"levels": {}, "limit": 0.45, "enabled": True}
    assert state["research_queue"] == []
    actions = {a["name"]: a for a in panel.get("/api/actions")}
    assert actions["experiment"]["allowed"] is True
    assert actions["critique"]["allowed"] is False
    assert "critique" in actions["critique"]["reason"]
    assert "query" in actions["research"]["params"]
    assert panel.get("/api/artworks") == []
    assert panel.get("/api/events") == []
    assert panel.get("/api/diary")["entries"] == []
    assert {c["name"] for c in panel.get("/api/doctor")} >= {"llm backend", "image backend"}


def test_forced_experiment_runs_in_background_and_image_is_served(panel: PanelClient) -> None:
    job = panel.run("experiment", {"prompt": "a calm blue field"})

    event = job["result"]["events"][0]
    assert event["action"] == "experiment" and event["status"] == "ok"
    assert event["params"] == {"prompt": "a calm blue field"}
    artworks = panel.get("/api/artworks")
    assert len(artworks) == 1 and artworks[0]["status"] == "draft"
    status, image = panel.request("GET", artworks[0]["image_url"])
    assert status == 200 and image[:8] == b"\x89PNG\r\n\x1a\n"
    assert panel.get(f"/api/artworks/{artworks[0]['id']}")["title"]
    assert panel.get("/api/events")[0]["action"] == "experiment"


def test_dry_run_and_artist_choice(panel: PanelClient) -> None:
    job = panel.run("experiment", dry_run=True)
    assert job["result"]["events"][0]["status"] == "dry_run"
    assert panel.get("/api/artworks") == []

    job = panel.run()  # the (stub) artist chooses
    assert job["result"]["events"][0]["action"] in {a["name"] for a in panel.get("/api/actions")}


def test_bad_tick_requests_are_rejected(panel: PanelClient) -> None:
    assert panel.post("/api/tick", {"action": "delete_everything"})[0] == 400
    assert panel.post("/api/tick", {"action": "research", "params": "x"})[0] == 400
    assert panel.post("/api/tick", {"params": {"query": "x"}})[0] == 400
    job_status, _ = panel.post("/api/tick", {"action": "seek_inspiration", "params": {"provider": "wikipedia"}})
    assert job_status == 200
    job = panel.wait_for_job()
    assert job["result"]["events"][0]["status"] == "error"  # strict forced params


def test_second_job_while_busy_is_refused() -> None:
    runner = JobRunner()
    release = threading.Event()
    runner.submit("slow", lambda: (release.wait(5), {})[1])
    with pytest.raises(BusyError):
        runner.submit("another", lambda: {})
    release.set()
    for _ in range(50):
        if not runner.busy():
            break
        time.sleep(0.05)
    assert runner.snapshot()["history"][0]["state"] == "done"


def test_full_review_flow_with_human_approval(panel: PanelClient) -> None:
    config = panel.root / "config.yaml"
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "require_human_approval: false", "require_human_approval: true"
        ),
        encoding="utf-8",
    )
    for action in ("experiment", "critique", "decide", "publish"):
        job = panel.run(action)
        assert job["result"]["events"][0]["status"] == "ok", job
    artwork = panel.get("/api/artworks?status=pending")[0]
    assert artwork["critique"]["scores"] and artwork["decision"]["choice"] == "publish"

    status, body = panel.post(f"/api/artworks/{artwork['id']}/approve")
    assert status == 200 and "published" in body["summary"]
    assert panel.get(f"/api/artworks/{artwork['id']}")["status"] == "published"
    assert panel.post(f"/api/artworks/{artwork['id']}/approve")[0] == 400

    status, gallery = panel.post("/api/gallery/build")
    assert status == 200
    status, html = panel.request("GET", gallery["url"])
    assert status == 200 and f"work-{artwork['id']}".encode() in html


def test_only_data_images_are_served(panel: PanelClient) -> None:
    panel.run("experiment")
    for path in (
        "/files/config.yaml",
        "/files/data/studio.db",
        "/files/data/logs/studio.jsonl",
        "/files/../config.yaml",
        "/files/data/artworks/../studio.db",
        "/static/../server.py",
    ):
        status, _ = panel.request("GET", path)
        assert status == 404, path


def test_cross_site_and_rebinding_requests_are_refused(panel: PanelClient) -> None:
    status, _ = panel.request("POST", "/api/tick", {"action": "rest"}, headers={"X-Studio-UI": ""})
    assert status == 403
    status, _ = panel.request(
        "POST", "/api/tick", {"action": "rest"}, headers={"Content-Type": "text/plain"}
    )
    assert status == 415
    connection = http.client.HTTPConnection("127.0.0.1", panel.port, timeout=10)
    connection.request("GET", "/api/status", headers={"Host": "evil.example:80"})
    assert connection.getresponse().status == 403
    connection.close()


def test_loop_runs_ticks_and_stops(panel: PanelClient) -> None:
    status, body = panel.post("/api/loop/start", {"min_minutes": 0, "max_minutes": 0})
    assert status == 200 and body["running"] is True
    assert panel.post("/api/tick", {"action": "rest"})[0] == 409  # manual runs wait for the loop
    deadline = time.monotonic() + 30
    while panel.get("/api/status")["loop"]["ticks_run"] < 1 and time.monotonic() < deadline:
        time.sleep(0.1)
    assert panel.get("/api/status")["loop"]["ticks_run"] >= 1

    panel.post("/api/loop/stop")
    deadline = time.monotonic() + 15
    while panel.get("/api/status")["loop"]["running"] and time.monotonic() < deadline:
        time.sleep(0.1)
    assert panel.get("/api/status")["loop"]["running"] is False
    assert panel.get("/api/events")[0]["action"]


def test_loop_honours_stop_file(panel: PanelClient) -> None:
    (panel.root / "STOP").touch()
    assert panel.post("/api/loop/start", {"min_minutes": 0, "max_minutes": 0})[0] == 400
    (panel.root / "STOP").unlink()
    panel.post("/api/loop/start", {"min_minutes": 0, "max_minutes": 0.01})
    (panel.root / "STOP").touch()
    deadline = time.monotonic() + 20
    while panel.get("/api/status")["loop"]["running"] and time.monotonic() < deadline:
        time.sleep(0.1)
    loop = panel.get("/api/status")["loop"]
    assert loop["running"] is False
    assert "STOP" in (loop["stopped_reason"] or "")


def test_make_server_refuses_non_local_host(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        make_server(write_offline_config(tmp_path / "config.yaml"), host="0.0.0.0", port=0)


def test_requests_tab_lists_and_answers_requests(panel) -> None:
    db = Database(panel.root / "data" / "studio.db")
    db.initialize()
    request_id = db.add_request("Give me gradient fills", "Soft light", "reflection")
    assert panel.get("/api/status")["open_requests"] == 1

    listed = panel.get("/api/requests")["requests"]
    assert listed[0]["ask"] == "Give me gradient fills"

    status, answered = panel.post(f"/api/requests/{request_id}", {"status": "approved", "reply": "Working on it"})
    assert status == 200 and answered["status"] == "approved" and answered["reply"] == "Working on it"
    assert panel.get("/api/status")["open_requests"] == 0
    status, _ = panel.post(f"/api/requests/{request_id}", {"status": "nonsense"})
    assert status == 400
