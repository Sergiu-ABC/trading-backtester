"""The dashboard: its data, its updates feed and its local server (no network beyond this computer)."""
import json
import shutil
import threading
import urllib.error
import urllib.request

import pytest

from bot.backtest import run_backtest
from bot.config import ROOT, load_config
from bot.memory.journal import Journal
from bot.ui.server import make_server
from bot.ui.state import build_state, describe_system
from bot.updates import chat, post, recent


@pytest.fixture
def project(tmp_path):
    shutil.copytree(ROOT / "config", tmp_path / "config")
    return tmp_path


@pytest.fixture
def server(project):
    httpd = make_server(project, 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", project
    httpd.shutdown()
    httpd.server_close()


def _get(url, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=10) as reply:
        return reply.status, reply.read().decode()


def _post(url, payload, headers=None):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(request, timeout=10) as reply:
        return reply.status, json.loads(reply.read())


def test_feed_keeps_order_and_only_returns_new_lines(project):
    first = post("first", root=project)
    second = post("second", root=project)
    assert [u["text"] for u in recent(project)] == ["first", "second"]
    assert [u["id"] for u in recent(project, after=first["id"])] == [second["id"]]
    assert recent(project, after=second["id"]) == []
    assert first["kind"] == "update" and first["ts"].endswith("+00:00")


def test_chat_records_question_and_answer_and_drives_the_kill_switch(project):
    asked, reply = chat("/stop", project)
    assert asked["kind"] == "you" and reply["kind"] == "reply" and "ON" in reply["text"]
    assert (project / "data" / "STOP").exists()
    assert "OFF" in chat("/resume", project)[1]["text"]
    assert not (project / "data" / "STOP").exists()
    assert "/status" in chat("what can you do?", project)[1]["text"]     # anything else gets the help
    assert len(recent(project)) == 6


def test_state_of_an_empty_project(project):
    state = build_state(project)
    assert state["runs"] == [] and state["run"] is None and state["evidence"] == [] and state["positions"] == []
    assert state["kill_switch"] is False
    assert state["system"]["rules"], "the active system should describe at least one rule"
    json.dumps(state, allow_nan=False)


def test_state_shows_the_recorded_evidence_and_run(project, cfg, frame):
    settings = load_config(project).settings
    system = settings.active_system or "intraday"
    label = f"{system} final exam: both / {load_config(project, settings.active_system).settings.costs.profile}"
    journal = Journal(project / settings.db_path)
    result = run_backtest(cfg, frame, journal=journal, label=label)
    other = run_backtest(cfg, frame, journal=journal, label="something else", side="long")
    journal.close()

    state = build_state(project)
    json.dumps(state, allow_nan=False)
    assert len(state["runs"]) == 2 and state["runs"][0]["label"] == "something else"     # newest first
    evidence = state["evidence"]
    assert [e["title"] for e in evidence] == ["Final exam"]
    assert evidence[0]["trades"] == len(result.trades) and evidence[0]["days"] == len(result.dates)
    assert evidence[0]["net"] == pytest.approx(result.metrics["net"])
    run = state["run"]                                                                 # the evidence run is shown by default
    assert run["label"] == label and len(run["equity"]) == len(result.dates)
    assert run["trade_count"] == len(result.trades) and len(run["trades"]) == min(50, len(result.trades))
    assert run["trades"][0]["exit_date"] >= run["trades"][-1]["exit_date"]             # latest trades first

    picked = build_state(project, state["runs"][0]["id"])
    assert picked["run"]["label"] == "something else" and picked["run"]["trade_count"] == len(other.trades)


def test_rule_description_is_plain_language():
    system = describe_system(load_config(ROOT, "swing"), "swing")
    assert any(rule.startswith("Buys a stock when it closes above its highest price") for rule in system["rules"])
    assert dict(system["facts"])["Borrowed money"] == "none"


def test_server_serves_page_state_updates_and_chat(server):
    url, project = server
    status, page = _get(url + "/")
    assert status == 200 and "<h2 id=\"h-updates\">Updates</h2>" in page
    assert json.loads(_get(url + "/api/state")[1])["kill_switch"] is False
    status, body = _post(url + "/api/chat", {"text": "/stop"})
    assert status == 200 and [u["kind"] for u in body["updates"]] == ["you", "reply"]
    assert json.loads(_get(url + "/api/state")[1])["kill_switch"] is True
    updates = json.loads(_get(url + "/api/updates?after=0")[1])["updates"]
    assert [u["text"] for u in updates][0] == "/stop" and len(updates) == 2
    assert json.loads(_get(url + f"/api/updates?after={updates[-1]['id']}")[1])["updates"] == []


@pytest.mark.parametrize("headers", [{"Host": "evil.example"}, {"Origin": "https://evil.example"}])
def test_server_refuses_other_sites(server, headers):
    url, project = server
    with pytest.raises(urllib.error.HTTPError) as get_error:
        _get(url + "/api/state", headers)
    assert get_error.value.code == 403
    with pytest.raises(urllib.error.HTTPError) as post_error:
        _post(url + "/api/chat", {"text": "/stop"}, headers)
    assert post_error.value.code == 403
    assert not (project / "data" / "STOP").exists()


def test_server_rejects_bad_messages(server):
    url, _ = server
    for payload in ({"text": "   "}, {"nope": 1}):
        with pytest.raises(urllib.error.HTTPError) as error:
            _post(url + "/api/chat", payload)
        assert error.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as error:
        _get(url + "/api/unknown")
    assert error.value.code == 404
