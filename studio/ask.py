"""One question -> schema-grounded prompt -> model-written pandas -> sandboxed result.

The snippet runs in a separate Python process with the project's own pandas, a
whitelist of builtins, no inherited environment and a hard timeout, so a bad
answer cannot take the server down or read the user's keys.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from studio import llm

WORKER = Path(__file__).with_name("_ask_worker.py")
TIMEOUT = 30
MAX_QUESTION = 500
SAMPLE_VALUES = 6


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


def ask(df, question):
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
    code = llm.generate_code(question, schema)
    result = run_code(df, code)
    repaired = False
    if _can_repair(result):
        try:
            second = llm.generate_code(question, schema, repair={
                "code": code,
                "error": result["answer"].get("message", "the code failed"),
            })
        except llm.LLMError:
            second = ""
        if second and second != code:
            retry = run_code(df, second)
            code, result = second, retry
            repaired = not _failed(retry)
    return {
        "question": question,
        "code": code,
        "provider": state["provider"],
        "model": state["model"],
        "answer": result["answer"],
        "chart": result.get("chart"),
        "repaired": repaired,
    }


def _failed(result):
    return (result.get("answer") or {}).get("kind") == "error"


def _can_repair(result):
    message = (result.get("answer") or {}).get("message", "")
    return _failed(result) and "took longer" not in message


def run_code(df, code):
    """Execute the snippet in a child process and return its structured answer."""
    with tempfile.TemporaryDirectory(prefix="datapilot-ask-") as folder:
        csv_path = Path(folder) / "data.csv"
        df.to_csv(csv_path, index=False)
        request = json.dumps({"data": str(csv_path), "code": code})
        env = {name: os.environ[name] for name in ("PATH", "SYSTEMROOT", "TEMP", "TMP")
               if name in os.environ}
        env["PYTHONIOENCODING"] = "utf-8"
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
