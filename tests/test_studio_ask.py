"""The Ask tab must speak both transports and run model code in a child process."""

import datetime
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest

from studio import ask, codegen, llm


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "DATAPILOT_LLM_PROVIDER",
                 "DATAPILOT_LLM_BASE_URL", "DATAPILOT_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)


class _Handler(BaseHTTPRequestHandler):
    """A stand-in for either provider, answering in whichever shape was called."""

    reply = "result = df['amount'].mean()"
    last_body = None
    last_headers = None
    last_path = ""

    def do_POST(self):  # noqa: N802 - http.server's spelling
        length = int(self.headers.get("Content-Length", 0))
        type(self).last_body = json.loads(self.rfile.read(length) or b"{}")
        type(self).last_headers = dict(self.headers)
        type(self).last_path = self.path
        if self.path.endswith(":generateContent"):
            payload = {"candidates": [{"content": {"parts": [{"text": type(self).reply}]}}]}
        else:
            payload = {"choices": [{"message": {"content": type(self).reply}}]}
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


@pytest.fixture
def endpoint():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def frame():
    return pd.DataFrame({"group": ["a", "a", "b"], "amount": [1.0, 2.0, 3.0]})


def test_status_is_honest_when_nothing_is_configured():
    state = llm.status()
    assert state["configured"] is False
    assert state["provider"] is None
    assert "GEMINI_API_KEY" in state["reason"]


def test_one_key_is_enough_to_pick_a_provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    state = llm.status()
    assert state["configured"] is True
    assert state["provider"] == "gemini"
    assert state["model"] == "gemini-2.5-flash"
    assert "key" not in state


def test_an_openai_compatible_base_needs_no_key(monkeypatch):
    monkeypatch.setenv("DATAPILOT_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    state = llm.status()
    assert state["configured"] is True
    assert state["provider"] == "openai"


def test_gemini_transport_asks_generate_content(endpoint, monkeypatch):
    monkeypatch.setenv("DATAPILOT_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test")
    monkeypatch.setenv("DATAPILOT_LLM_BASE_URL", endpoint)
    _Handler.reply = "```python\nresult = df['amount'].mean()\n```"
    code = llm.generate_code("What is the mean amount?", "amount (float64)")
    assert code == "result = df['amount'].mean()"
    assert _Handler.last_headers["X-Goog-Api-Key"] == "gemini-test"
    assert _Handler.last_path.endswith(":generateContent")
    assert "What is the mean amount?" in _Handler.last_body["contents"][0]["parts"][0]["text"]


def test_openai_transport_sends_the_system_prompt(endpoint, monkeypatch):
    monkeypatch.setenv("DATAPILOT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("DATAPILOT_LLM_BASE_URL", endpoint)
    _Handler.reply = "result = len(df)"
    code = llm.generate_code("How many rows?", "group (object)")
    assert code == "result = len(df)"
    assert _Handler.last_headers["Authorization"] == "Bearer sk-test"
    assert _Handler.last_body["messages"][0]["content"] == llm.SYSTEM
    assert "How many rows?" in _Handler.last_body["messages"][1]["content"]


def test_extract_code_keeps_only_the_fence():
    text = "Sure. Here you go:\n\n```python\nresult = df.shape[0]\n```\n"
    assert llm.extract_code(text) == "result = df.shape[0]"


def test_extract_code_rejects_prose():
    with pytest.raises(llm.LLMError):
        llm.extract_code("I would group by category and count the rows.")


def test_the_child_process_returns_a_number(frame):
    result = ask.run_code(frame, "result = df['amount'].mean()")
    assert result["answer"]["kind"] == "number"
    assert result["answer"]["value"] == 2.0


def test_the_child_process_returns_a_table(frame):
    result = ask.run_code(frame, "result = df.groupby('group')['amount'].sum().reset_index()")
    assert result["answer"]["kind"] == "table"
    assert result["answer"]["columns"] == ["group", "amount"]
    assert result["answer"]["rows"] == [["a", 3.0], ["b", 3.0]]


def test_the_child_process_draws_a_chart(frame):
    result = ask.run_code(frame, "fig, ax = plt.subplots()\nax.bar(df['group'], df['amount'])\nresult = 'bar chart'")
    assert result["answer"]["kind"] == "text"
    assert result["chart"].startswith("data:image/png;base64,")


def test_the_child_process_blocks_imports(frame):
    result = ask.run_code(frame, "import os\nresult = os.getcwd()")
    assert result["answer"]["kind"] == "error"
    assert "ImportError" in result["answer"]["message"]


def test_a_blank_question_is_refused(frame):
    with pytest.raises(ValueError):
        ask.ask(frame, "   ")


def test_ask_says_so_when_no_provider_is_configured(frame):
    with pytest.raises(llm.LLMUnavailable):
        ask.ask(frame, "How many rows?")


def test_ask_runs_end_to_end_without_a_network(frame, monkeypatch):
    monkeypatch.setenv("DATAPILOT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(llm, "generate_code", lambda question, schema, repair=None, history=None: "result = len(df)")
    result = ask.ask(frame, "How many rows are there?")
    assert result["answer"] == {"kind": "number", "value": 3.0}
    assert result["provider"] == "openai"
    assert result["code"] == "result = len(df)"
    assert result["chart"] is None
    assert result["repaired"] is False


def test_the_repair_prompt_carries_the_failure():
    text = llm.build_prompt("How many rows?", "amount (float64)",
                            repair={"code": "result = df['gone'].mean()", "error": "KeyError: 'gone'"})
    assert "How many rows?" in text
    assert "result = df['gone'].mean()" in text
    assert "KeyError: 'gone'" in text


def test_a_broken_first_attempt_is_retried_once(frame, monkeypatch):
    monkeypatch.setenv("DATAPILOT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    calls = []

    def fake(question, schema, repair=None, history=None):
        calls.append(repair)
        return "result = len(df)" if repair else "result = df['gone'].mean()"

    monkeypatch.setattr(llm, "generate_code", fake)
    result = ask.ask(frame, "How many rows are there?")
    assert len(calls) == 2
    assert calls[0] is None
    assert "gone" in calls[1]["code"]
    assert "KeyError" in calls[1]["error"]
    assert result["repaired"] is True
    assert result["answer"] == {"kind": "number", "value": 3.0}


def test_a_second_failure_is_shown_not_hidden(frame, monkeypatch):
    monkeypatch.setenv("DATAPILOT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    replies = iter(["result = df['first'].mean()", "result = df['second'].mean()"])

    monkeypatch.setattr(llm, "generate_code", lambda question, schema, repair=None, history=None: next(replies))
    result = ask.ask(frame, "How many rows are there?")
    assert result["repaired"] is False
    assert result["answer"]["kind"] == "error"
    assert "second" in result["answer"]["message"]
    assert result["code"] == "result = df['second'].mean()"


def test_the_gate_accepts_ordinary_pandas():
    codegen.check("result = df.groupby('group')['amount'].mean().reset_index()")
    codegen.check("# assumes: amount is revenue\nresult = len(df)")


@pytest.mark.parametrize("snippet", [
    "result = df.to_dict()",
    "result = df['when'].to_frame()",
    "result = pd.to_datetime(df['when'])",
    "result = df['amount'].to_numpy().tolist()",
    "result = df.to_string()",
])
def test_the_gate_keeps_in_memory_conversions(snippet):
    codegen.check(snippet)


@pytest.mark.parametrize("snippet", [
    "import os\nresult = os.getcwd()",
    "result = eval('1+1')",
    "result = df.__class__",
    "result = getattr(df, 'shape')",
    "from subprocess import run",
    "result = pd.read_pickle('model.pkl')",
    "result = pd.read_csv('secrets.csv')",
    "df.to_csv('out.csv')\nresult = len(df)",
    "df.to_pickle('/tmp/x')\nresult = 1",
    "fig.savefig('chart.png')\nresult = 1",
    "result = np.load('weights.npy')",
    "result = pd.io.common.get_handle('x')",
])
def test_the_gate_refuses_a_snippet_before_it_runs(snippet):
    with pytest.raises(codegen.CodeRejected):
        codegen.check(snippet)


def test_the_gate_names_the_file_verb_it_refused():
    with pytest.raises(codegen.CodeRejected) as caught:
        codegen.check("result = pd.read_pickle('model.pkl')")
    assert "read_pickle" in str(caught.value)


def test_the_gate_explains_the_refusal():
    with pytest.raises(codegen.CodeRejected) as caught:
        codegen.check("import os\nresult = 1")
    assert "os" in str(caught.value)


def test_a_refused_snippet_becomes_an_error_answer(frame):
    result = ask._checked_run(frame, "import os\nresult = 1")
    assert result["answer"]["kind"] == "error"
    assert "os" in result["answer"]["message"]


def test_an_edited_snippet_runs_without_the_model(frame, monkeypatch):
    monkeypatch.setenv("DATAPILOT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(llm, "generate_code", pytest.fail)
    result = ask.run_existing(frame, "result = df['amount'].max()")
    assert result["answer"] == {"kind": "number", "value": 3.0}
    assert result["question"] is None
    assert result["repaired"] is False


def test_an_edited_snippet_is_still_gated(frame):
    with pytest.raises(codegen.CodeRejected):
        ask.run_existing(frame, "import os\nresult = 1")


def test_history_reaches_the_prompt():
    text = llm.build_prompt(
        "And per group?", "group (object)\namount (float64)",
        history="1. Q: What is the total amount?\n   Code: result = df['amount'].sum()")
    assert "Earlier turns" in text
    assert "What is the total amount?" in text
    assert text.index("Earlier turns") < text.index("And per group?")


def test_the_prompt_states_todays_date():
    text = llm.build_prompt("How many in the last month?", "amount (float64)")
    assert "Today is " in text
    assert datetime.date.today().isoformat() in text


def test_history_is_bounded():
    turns = [{"question": f"q{i}", "code": "result = 1", "summary": "number 1"} for i in range(9)]
    text = ask.history_text(turns)
    assert "q8" in text and "q7" in text
    assert "q5" not in text


def test_a_stated_assumption_is_surfaced(frame, monkeypatch):
    monkeypatch.setenv("DATAPILOT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(
        llm, "generate_code",
        lambda question, schema, repair=None, history=None:
            "# assumes: profit means revenue minus cost\nresult = len(df)")
    result = ask.ask(frame, "How profitable is it?")
    assert result["assumption"] == "profit means revenue minus cost"
    assert result["code"].startswith("# assumes:")


def test_follow_ups_fit_the_shape_of_the_answer(frame):
    chips = ask._next_steps(frame, {"kind": "table", "columns": ["group", "amount"], "rows": []})
    assert 1 <= len(chips) <= 3
    assert any("group" in chip for chip in chips)
    assert ask._next_steps(frame, {"kind": "error", "message": "boom"}) == []


def test_follow_ups_never_suggest_an_identifier():
    frame = pd.DataFrame({"id": [1, 2, 3], "amount": [1.0, 2.0, 3.0]})
    chips = ask._next_steps(frame, {"kind": "number", "value": 3})
    assert chips
    assert not any("id" in chip.split() for chip in chips)
    assert any("amount" in chip for chip in chips)
