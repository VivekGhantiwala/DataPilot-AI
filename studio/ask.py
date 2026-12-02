"""One question -> schema-grounded prompt -> model-written pandas -> sandboxed result.

The snippet runs in a separate Python process with the project's own pandas, a
whitelist of builtins, no inherited environment and a hard timeout, so a bad
answer cannot take the server down or read the user's keys. A static AST gate
(studio/codegen.py) refuses imports and private attributes before that process
starts, and its reason is fed back into the single repair attempt.
"""

import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from studio import codegen, llm

WORKER = Path(__file__).with_name("_ask_worker.py")
TIMEOUT = 30
MAX_QUESTION = 500
MAX_HISTORY = 3
SAMPLE_VALUES = 6
HISTORY_CODE = 600
HISTORY_SUMMARY = 200


def schema_summary(df):
    """A compact, honest description of the frame the snippet will receive."""
    lines = [f"{len(df)} rows, {len(df.columns)} columns"]
    for column in df.columns:
        series = df[column]
        dtype = str(series.dtype)
        missing = int(series.isna().sum())
        example = ""
        try:
            values = series.dropna().unique()[:SAMPLE_VALUES]
            rendered = [str(value)[:40] for value in values]
            if rendered:
                example = " e.g. " + ", ".join(rendered)
        except (TypeError, ValueError):
            example = ""
        lines.append(f"- {column} ({dtype}, {series.nunique(dropna=True)} unique, "
                     f"{missing} missing){example}")
    return "\n".join(lines)


def ask(df, question, history=None):
    """Answer one question end to end. Raises llm.LLMError on provider failure."""
    question = (question or "").strip()
    if not question:
        raise ValueError("Type a question about the data.")
    if len(question) > MAX_QUESTION:
        raise ValueError(f"Keep the question under {MAX_QUESTION} characters.")
    state = llm.status()
    if not state["configured"]:
        raise llm.LLMUnavailable(state["reason"])
    schema = schema_summary(df)
    earlier = history_text(history)
    started = time.perf_counter()
    code = llm.generate_code(question, schema, history=earlier)
    result = _checked_run(df, code)
    repaired = False
    if _can_repair(result):
        try:
            second = llm.generate_code(question, schema, history=earlier, repair={
                "code": code,
                "error": result["answer"].get("message", "the code failed"),
            })
        except llm.LLMError:
            second = ""
        if second and second != code:
            retry = _checked_run(df, second)
            code, result = second, retry
            repaired = not _failed(retry)
    return {
        "question": question,
        "code": code,
        "provider": state["provider"],
        "model": state["model"],
        "answer": _explain(result["answer"], df),
        "chart": result.get("chart"),
        "repaired": repaired,
        "assumption": _assumption(code),
        "suggestions": _next_steps(df, result["answer"]),
        "durationMs": int((time.perf_counter() - started) * 1000),
    }


def run_existing(df, code):
    """Run a snippet the user edited. A refusal raises; nothing is repaired."""
    code = (code or "").strip()
    if not code:
        raise ValueError("There is no code to run.")
    if len(code) > codegen.MAX_CHARS:
        raise ValueError(f"Keep the snippet under {codegen.MAX_CHARS} characters.")
    started = time.perf_counter()
    codegen.check(code)
    result = run_code(df, code)
    state = llm.status()
    return {
        "question": None,
        "code": code,
        "provider": state.get("provider"),
        "model": state.get("model"),
        "answer": _explain(result["answer"], df),
        "chart": result.get("chart"),
        "repaired": False,
        "assumption": None,
        "suggestions": _next_steps(df, result["answer"]),
        "durationMs": int((time.perf_counter() - started) * 1000),
    }


def history_text(history):
    """Render the last few turns so a follow-up has something to stand on."""
    if not history:
        return ""
    turns = [turn for turn in history
             if isinstance(turn, dict) and str(turn.get("question") or "").strip()]
    if not turns:
        return ""
    lines = []
    for index, turn in enumerate(turns[-MAX_HISTORY:], 1):
        lines.append(f"{index}. Q: {str(turn.get('question'))[:MAX_QUESTION]}")
        code = str(turn.get("code") or "").strip()[:HISTORY_CODE]
        if code:
            lines.append("   Code: " + code.replace("\n", " | "))
        summary = str(turn.get("summary") or "").strip()[:HISTORY_SUMMARY]
        if summary:
            lines.append("   Result: " + summary)
    return "\n".join(lines)


def summarise(answer):
    """One line about a finished answer, safe to feed back as history."""
    answer = answer or {}
    kind = answer.get("kind")
    if kind == "number":
        value = answer.get("value")
        text = (f"{value:,.3f}".rstrip("0").rstrip(".")
                if isinstance(value, (int, float)) else str(value))
        return "number " + text
    if kind == "table":
        columns = ", ".join(str(c) for c in (answer.get("columns") or []))
        rows = answer.get("totalRows") or answer.get("rowCount") or len(answer.get("rows") or [])
        return f"table ({rows} rows): {columns}"
    if kind == "text":
        return "text: " + str(answer.get("value") or "")[:120]
    if kind == "error":
        return "error: " + str(answer.get("message") or "")[:120]
    return str(kind or "answer")


def _checked_run(df, code):
    """Gate the snippet statically, then run it in the child process."""
    try:
        codegen.check(code)
    except codegen.CodeRejected as exc:
        return {"answer": {"kind": "error", "message": str(exc)}}
    return run_code(df, code)


def _failed(result):
    return (result.get("answer") or {}).get("kind") == "error"


def _can_repair(result):
    message = (result.get("answer") or {}).get("message", "")
    return _failed(result) and "took longer" not in message


def _explain(answer, df):
    """Turn a traceback line into something a person can act on."""
    answer = dict(answer or {})
    if answer.get("kind") != "error":
        return answer
    detail = str(answer.get("message") or "")
    columns = [str(c) for c in df.columns]
    match = re.search(r"KeyError: ['\"]([^'\"]+)['\"]", detail)
    if match:
        name = match.group(1)
        near = difflib.get_close_matches(name, columns, n=2, cutoff=0.4)
        hint = (" Closest: " + ", ".join(repr(c) for c in near) + "." if near
                else " Columns: " + ", ".join(columns[:12]) + ".")
        answer["message"] = f"The frame has no column named {name!r}.{hint}"
    else:
        match = re.search(r"NameError: name ['\"]([^'\"]+)['\"] is not defined", detail)
        if match:
            near = difflib.get_close_matches(match.group(1), columns, n=2, cutoff=0.4)
            hint = (" Did you mean " + ", ".join(repr(c) for c in near) + "?"
                    if near else "")
            answer["message"] = (f"The snippet used a name that does not exist: "
                                 f"{match.group(1)!r}.{hint}")
        elif "unsupported operand type" in detail or "could not convert" in detail:
            answer["message"] = "The snippet did arithmetic on text. Convert the column first."
        elif "division by zero" in detail.lower() or "ZeroDivisionError" in detail:
            answer["message"] = "The snippet divided by zero — the group it computed was empty."
        elif "no numeric data to plot" in detail:
            answer["message"] = "There was nothing numeric to plot."
    answer["detail"] = detail[:400]
    return answer


def _assumption(code):
    """The model's stated reading of an ambiguous question, if it gave one."""
    for line in (code or "").splitlines():
        text = line.strip()
        if not text:
            continue
        if not text.startswith("#"):
            return None
        match = re.match(r"#\s*(?:assumes?|reads as|interpretation)\s*:?\s*(.+)",
                         text, re.IGNORECASE)
        return match.group(1).strip()[:160] if match else None
    return None


def _is_numeric(df, column):
    try:
        return bool(pd.api.types.is_numeric_dtype(df[column]))
    except (KeyError, TypeError):
        return False


def _identifierish(column):
    """Columns that name a row rather than describe it — never worth averaging."""
    name = str(column).strip().lower()
    return name in ("id", "index", "idx", "row") or name.endswith("_id")


def _next_steps(df, answer):
    """Up to three follow-up questions that fit the shape of what came back."""
    kind = (answer or {}).get("kind")
    if kind == "error":
        return []
    columns = [str(c) for c in df.columns if not _identifierish(c)]
    numeric = [c for c in columns if _is_numeric(df, c)]
    labels = [c for c in columns if c not in numeric]
    dates = [c for c in columns
             if re.search(r"(^|_)(date|day|month|year|time|week|quarter)($|_)",
                          c, re.IGNORECASE)]
    if not (numeric or labels):
        columns = [str(c) for c in df.columns]
        numeric = [c for c in columns if _is_numeric(df, c)]
        labels = [c for c in columns if c not in numeric]
        dates = []
    steps = []
    if kind == "table":
        produced = [str(c) for c in (answer.get("columns") or [])]
        label = produced[0] if produced else (labels or columns or [None])[0]
        metric = produced[1] if len(produced) > 1 else (numeric or [None])[0]
        if label and metric and label != metric:
            steps.append(f"Chart {metric} by {label}")
            steps.append(f"Top 5 {label} by {metric}")
            steps.append(f"Share of {metric} by {label}")
    elif kind == "number":
        if labels:
            steps.append(f"Show this per {labels[0]}")
        if dates and numeric:
            steps.append(f"How has {numeric[0]} changed over {dates[0]}?")
        if numeric:
            steps.append(f"What is the average {numeric[0]}?")
    elif kind == "text":
        if numeric:
            steps.append(f"What is the average {numeric[0]}?")
            steps.append(f"Show the distribution of {numeric[0]}")
    return steps[:3]


def run_code(df, code):
    """Execute the snippet in a child process and return its structured answer."""
    with tempfile.TemporaryDirectory(prefix="datapilot-ask-") as folder:
        csv_path = Path(folder) / "data.csv"
        df.to_csv(csv_path, index=False)
        request = json.dumps({"data": str(csv_path), "code": code})
        env = {name: os.environ[name] for name in ("PATH", "SYSTEMROOT", "TEMP", "TMP")
               if name in os.environ}
        env["PYTHONIOENCODING"] = "utf-8"
        # The child gets no HOME, so matplotlib's fallback to Path.home() raises
        # on Windows. Point its cache at the throwaway folder instead of
        # widening the environment, which would also leak the server's secrets.
        config = Path(folder) / "mplconfig"
        config.mkdir()
        env["MPLCONFIGDIR"] = str(config)
        try:
            process = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", str(WORKER)],
                input=request.encode("utf-8"),
                capture_output=True,
                timeout=TIMEOUT,
                env=env,
                cwd=folder,
            )
        except subprocess.TimeoutExpired:
            return {"answer": {"kind": "error",
                               "message": f"The analysis took longer than {TIMEOUT} seconds and was stopped."}}
    stdout = process.stdout.decode("utf-8", "replace").strip()
    if process.returncode != 0:
        detail = (process.stderr.decode("utf-8", "replace").strip().splitlines() or ["unknown error"])[-1]
        return {"answer": {"kind": "error",
                           "message": f"The analysis process failed ({detail[:300]})."}}
    try:
        payload = json.loads(stdout.splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return {"answer": {"kind": "error", "message": "The analysis process returned no usable result."}}
    return {"answer": payload.get("answer") or {"kind": "text", "value": ""},
            "chart": payload.get("chart")}
