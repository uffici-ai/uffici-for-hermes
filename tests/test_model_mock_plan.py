"""The deterministic model's governance-plan marker (#3410): a marked turn calls
``submit_governance_plan`` with one ``connect_integration`` entry — by name, or through
Hermes's ``tool_call`` bridge — and the turn it resumes quotes the platform's answer. The
approval's wake, a NEW turn whose request carries the earlier plan call, runs the entry with
exactly its arguments, and that turn's resume quotes the change's result. Every answer is
derived from what the platform returned, never a fixed string.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

MOCK = Path(__file__).resolve().parents[1] / "dev" / "model_mock" / "server.py"
PORT = 18147
BASE = f"http://127.0.0.1:{PORT}"

ARGS = {"type": "mcp", "name": "Smoke CRM"}


def offered(*names: str) -> list[dict]:
    return [{"type": "function", "function": {"name": n, "parameters": {}}} for n in names]


DIRECT = offered("submit_governance_plan", "connect_integration")
BRIDGED = [
    {
        "type": "function",
        "function": {
            "name": "tool_search",
            "description": "Available: submit_governance_plan, connect_integration.",
            "parameters": {},
        },
    },
    {"type": "function", "function": {"name": "tool_call", "parameters": {}}},
]

MARKED = {"role": "user", "content": "Ada: connect the CRM, please. [plan-a-change]"}
PLAN_CALL = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "call_mock_plan",
            "type": "function",
            "function": {"name": "submit_governance_plan", "arguments": "{}"},
        }
    ],
}
PLAN_RESULT = {
    "role": "tool",
    "tool_call_id": "call_mock_plan",
    "content": '{"ok": false, "error": "needs_approval"}',
}
#: The first turn, as the resumed session carries it when the approval wakes the agent.
FIRST_TURN = [MARKED, PLAN_CALL, PLAN_RESULT, {"role": "assistant", "content": "[mock] waiting"}]
APPROVED = {"role": "user", "content": "Ada: Approved — please go ahead."}
CHANGE_CALL = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "call_mock_change",
            "type": "function",
            "function": {"name": "connect_integration", "arguments": "{}"},
        }
    ],
}


@pytest.fixture
def mock_log(tmp_path: Path):
    log = tmp_path / "mock.log"
    with log.open("w") as out:
        process = subprocess.Popen(  # noqa: S603 - our own file, fixed argv
            [sys.executable, str(MOCK)],
            env={"MODEL_MOCK_PORT": str(PORT), "PATH": "/usr/bin:/bin"},
            stdout=out,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(100):
            try:
                urllib.request.urlopen(f"{BASE}/healthz", timeout=0.5).read()
                break
            except (urllib.error.URLError, OSError):
                time.sleep(0.1)
        else:  # pragma: no cover - only if the mock cannot start at all
            process.kill()
            pytest.fail("the model mock never came up")
        yield log
        process.terminate()
        process.wait(timeout=5)


def ask(messages: list[dict], tools: list[dict] | None = None) -> dict:
    body = json.dumps(
        {"model": "mock-model", "stream": False, "messages": messages, "tools": tools or []}
    ).encode()
    request = urllib.request.Request(
        f"{BASE}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    return json.loads(urllib.request.urlopen(request, timeout=5).read())["choices"][0]["message"]


def lines(log: Path, count: int) -> list[str]:
    for _ in range(50):
        found = [line for line in log.read_text().splitlines() if line.startswith("[mock] request")]
        if len(found) >= count:
            return found
        time.sleep(0.05)
    return []


def sent(call: dict, tool: str) -> dict:
    arguments = json.loads(call["function"]["arguments"])
    if call["function"]["name"] == "tool_call":
        [inner] = arguments["calls"]
        assert inner["name"] == tool
        return inner["arguments"]
    assert call["function"]["name"] == tool
    return arguments


@pytest.mark.parametrize("tools", [DIRECT, BRIDGED])
def test_a_marked_turn_submits_a_plan_of_one_connect_entry(mock_log: Path, tools: list) -> None:
    [call] = ask([MARKED], tools)["tool_calls"]
    assert call["id"] == "call_mock_plan"
    assert sent(call, "submit_governance_plan") == {
        "entries": [{"tool": "connect_integration", "args": ARGS}]
    }
    assert "plans=True" in lines(mock_log, 1)[0]


def test_the_resumed_turn_quotes_what_the_plan_answered(mock_log: Path) -> None:
    message = ask([MARKED, PLAN_CALL, PLAN_RESULT], DIRECT)
    assert "tool_calls" not in message
    assert message["content"].startswith("[mock] the plan said:")
    assert "needs_approval" in message["content"]
    line = lines(mock_log, 1)[0]
    assert "plans=False plan_result=True" in line and "needs_approval" not in line


@pytest.mark.parametrize("tools", [DIRECT, BRIDGED])
def test_the_approvals_wake_runs_the_entry_with_exactly_its_arguments(
    mock_log: Path, tools: list
) -> None:
    [call] = ask([*FIRST_TURN, APPROVED], tools)["tool_calls"]
    assert call["id"] == "call_mock_change"
    assert sent(call, "connect_integration") == ARGS
    assert "changes=True" in lines(mock_log, 1)[0]


def test_the_changes_resume_quotes_its_result(mock_log: Path) -> None:
    result = {
        "role": "tool",
        "tool_call_id": "call_mock_change",
        "content": '{"finishAt": "/orgs/acme/integrations/new?type=mcp"}',
    }
    message = ask([*FIRST_TURN, APPROVED, CHANGE_CALL, result], DIRECT)
    assert "tool_calls" not in message
    assert message["content"].startswith("[mock] the change said:")
    assert "finishAt" in message["content"]
    assert "changes=False change_result=True" in lines(mock_log, 1)[0]


@pytest.mark.parametrize(
    "messages,tools",
    [
        ([MARKED], []),  # the plan tool is not offered
        ([*FIRST_TURN, APPROVED], offered("submit_governance_plan")),  # the change is not
        ([APPROVED], DIRECT),  # no plan was ever submitted
        ([*FIRST_TURN, APPROVED, CHANGE_CALL, PLAN_RESULT, APPROVED], DIRECT),  # ran once
        ([MARKED, PLAN_CALL, PLAN_RESULT, MARKED], DIRECT),  # the plan is submitted once
    ],
)
def test_a_turn_that_cannot_plan_or_change_answers_instead(
    mock_log: Path, messages: list, tools: list
) -> None:
    assert "tool_calls" not in ask(messages, tools)
    line = lines(mock_log, 1)[0]
    assert "plans=False" in line and "changes=False" in line
