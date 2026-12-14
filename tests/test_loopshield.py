import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent.llm import LLMError, MockLLM, RealLLM, parse_action
from agent.simulator import SCENARIOS, run_scenario, run_unguarded
from db.database import get_events, get_summary
from guard.exceptions import BudgetExceededError, LoopDetectedError
from guard.monitor import GuardConfig, LoopShield, find_loop


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "test.db")


@pytest.mark.parametrize("key, status, reason", [
    ("normal", "COMPLETED", "NONE"),
    ("direct_loop", "TERMINATED", "LOOP_DETECTED"),
    ("oscillating_loop", "TERMINATED", "LOOP_DETECTED"),
    ("runaway", "TERMINATED", "BUDGET_EXCEEDED"),
])
def test_scenarios(key, status, reason, db):
    result = run_scenario(key, db_path=db)
    assert (result["status"], result["termination_reason"]) == (status, reason)
    assert get_events(result["id"], db)


def test_loops_stop_at_the_earliest_point(db):
    assert run_scenario("direct_loop", db_path=db)["tool_calls"] == 3
    assert run_scenario("oscillating_loop", db_path=db)["tool_calls"] == 4


def test_summary_counts(db):
    for key in ("normal", "direct_loop", "oscillating_loop", "runaway"):
        run_scenario(key, db_path=db)
    summary = get_summary(db)
    assert summary["total_runs"] == 4
    assert summary["blocked_loops"] == 2
    assert summary["budget_stops"] == 1
    assert summary["total_saved"] > 0


@pytest.mark.parametrize("history, is_loop", [
    (list("AAA"), True),
    (list("AA"), False),
    (list("ABAB"), True),
    (list("ABA"), False),
    (list("ABCABC"), True),
    (list("ABCDE"), False),
    (list("AABA"), False),
])
def test_find_loop(history, is_loop):
    assert (find_loop(history, 3, 2, 3) is not None) == is_loop


def test_changing_results_are_not_a_loop():
    shield = LoopShield()
    progress = iter(range(10))
    for _ in range(10):
        shield.call_tool("check", lambda: next(progress), {})
    assert shield.error is None


def test_shield_stays_tripped():
    shield = LoopShield(GuardConfig(repeat_threshold=2))
    shield.call_tool("same", lambda: 1, {})
    with pytest.raises(LoopDetectedError):
        shield.call_tool("same", lambda: 1, {})
    with pytest.raises(LoopDetectedError):
        shield.start_step()


@pytest.mark.parametrize("config", [
    GuardConfig(max_steps=2),
    GuardConfig(max_api_calls=3),
    GuardConfig(max_cost_usd=0.00001),
])
def test_each_limit_stops_the_run(config, db):
    result = run_scenario("normal", config, db_path=db)
    assert result["termination_reason"] == "BUDGET_EXCEEDED"


def test_time_limit():
    now = [0.0]
    shield = LoopShield(GuardConfig(max_seconds=5), clock=lambda: now[0])
    now[0] = 6.0
    with pytest.raises(BudgetExceededError):
        shield.start_step()


def test_bad_model_output_is_rejected():
    with pytest.raises(LLMError):
        parse_action("sorry, I cannot")
    with pytest.raises(LLMError):
        parse_action('{"tool": "search_web"}')


# ---------- tests added for the live-AI upgrade ----------
def test_parse_action_ignores_chatter_and_fences():
    text = ('Sure!\n```json\n{"tool": "read_file", '
            '"args": {"path": "a.txt"}}\n```\nDone.')
    assert parse_action(text)["tool"] == "read_file"
    assert parse_action('{"final": "ok"} {"final": "second"}')["final"] == "ok"


def test_every_scenario_has_a_live_task():
    for info in SCENARIOS.values():
        assert info["live_task"]


def test_usage_log_has_one_entry_per_model_call(db):
    result = run_scenario("runaway", db_path=db)
    assert len(result["usage"]) == result["llm_calls"]
    tokens = [u["tokens"] for u in result["usage"]]
    assert tokens == sorted(tokens)


def test_save_false_leaves_the_database_alone(db):
    run_scenario("normal", save=False, db_path=db)
    assert get_summary(db)["total_runs"] == 0


def test_unguarded_costs_more_only_when_the_agent_misbehaves():
    for key in ("direct_loop", "oscillating_loop", "runaway"):
        guarded = run_scenario(key, save=False)
        assert run_unguarded(key)["cost"] > guarded["cost"] * 3
    normal = run_scenario("normal", save=False)
    assert run_unguarded("normal")["cost"] == normal["cost"]


def test_slightly_different_retries_still_hit_a_budget_limit(db):
    def policy(turn):
        return {"tool": "read_file", "args": {"path": f"missing{turn}.txt"}}

    result = run_scenario("direct_loop", llm=MockLLM(policy), db_path=db)
    assert result["termination_reason"] == "BUDGET_EXCEEDED"


@pytest.fixture
def fake_api(monkeypatch):
    """A tiny local server that talks like an OpenAI-compatible API."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    urllib.request.install_opener(None)
    state = {"mode": "loop", "calls": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            state["calls"] += 1
            if state["mode"] == "unauthorized":
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b"bad key")
                return
            if state["mode"] in ("native_call", "parse_failed"):
                err = {"error": {"message": "Tool choice is none, but model "
                                 "called a tool", "code": state["mode"] == "native_call"
                                 and "tool_use_failed" or "output_parse_failed",
                                 "failed_generation": json.dumps({
                                     "name": "search_web", "arguments": {
                                         "tool": "read_file",
                                         "args": {"path": "missing.txt"}}})}}
                self.send_response(400)
                self.end_headers()
                self.wfile.write(json.dumps(err).encode())
                return
            if state["mode"] == "busy_once" and state["calls"] == 1:
                self.send_response(429)
                self.send_header("Retry-After", "0")
                self.end_headers()
                return
            if state["mode"] == "final":
                text = '{"final": "done"}'
            else:
                text = ('Sure, my next move:\n```json\n{"tool": "read_file", '
                        '"args": {"path": "missing.txt"}}\n```')
            body = json.dumps({
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 12},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", state
    server.shutdown()
    server.server_close()


def test_real_model_stuck_in_a_loop_is_stopped(fake_api, db):
    url, state = fake_api
    result = run_scenario("direct_loop", llm=RealLLM("key", "m", url),
                          db_path=db)
    assert result["mode"] == "real"
    assert result["termination_reason"] == "LOOP_DETECTED"
    assert state["calls"] == 3


def test_real_model_that_finishes_is_not_stopped(fake_api, db):
    url, state = fake_api
    state["mode"] = "final"
    result = run_scenario("normal", llm=RealLLM("key", "m", url), db_path=db)
    assert result["status"] == "COMPLETED"


def test_rate_limit_is_retried(fake_api):
    url, state = fake_api
    state["mode"] = "busy_once"
    text, tokens_in, tokens_out = RealLLM("key", "m", url).chat(
        [{"role": "user", "content": "hi"}])
    assert state["calls"] == 2
    assert (tokens_in, tokens_out) == (40, 12)


def test_rejected_key_gives_a_clear_error(fake_api, db):
    url, state = fake_api
    state["mode"] = "unauthorized"
    with pytest.raises(LLMError, match="key was rejected"):
        RealLLM("key", "m", url).chat([{"role": "user", "content": "hi"}])
    result = run_scenario("normal", llm=RealLLM("key", "m", url), db_path=db)
    assert (result["status"], result["termination_reason"]) == (
        "FAILED", "LLM_ERROR")


def test_parse_action_accepts_native_function_call_shapes():
    assert parse_action('{"name": "read_file", "arguments": '
                        '{"path": "a.txt"}}') == {
        "tool": "read_file", "args": {"path": "a.txt"}}
    assert parse_action('{"name": "x", "arguments": "{\\"path\\": \\"b\\"}"}'
                        ) == {"tool": "x", "args": {"path": "b"}}
    wrapped = '{"name": "search_web", "arguments": {"tool": "read_file", ' \
              '"args": {"path": "c.txt"}}}'
    assert parse_action(wrapped) == {"tool": "read_file",
                                     "args": {"path": "c.txt"}}


def test_rejected_native_tool_call_is_recovered_and_loop_stopped(fake_api, db):
    url, state = fake_api
    state["mode"] = "native_call"
    result = run_scenario("direct_loop", llm=RealLLM("key", "m", url),
                          db_path=db)
    assert result["termination_reason"] == "LOOP_DETECTED"


def test_tool_name_prefixes_are_cleaned():
    for name in ("tool.read_file", "tool:read_file", "functions.read_file",
                 "tool.functions:read_file"):
        action = parse_action('{"tool": "%s", "args": {"path": "a"}}' % name)
        assert action["tool"] == "read_file"


def test_any_rejected_generation_is_recovered(fake_api, db):
    url, state = fake_api
    state["mode"] = "parse_failed"
    result = run_scenario("direct_loop", llm=RealLLM("key", "m", url),
                          db_path=db)
    assert result["termination_reason"] == "LOOP_DETECTED"
