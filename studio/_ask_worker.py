"""Run one model-written pandas snippet for the Ask tab.

This module is executed as a subprocess by studio/ask.py, never imported by the
server. It reads one JSON request from stdin, loads the CSV, executes the
snippet against a restricted namespace, and prints one JSON response.

The guardrails are defence in depth, not a security boundary: the model code
runs with a whitelist of builtins and no access to the environment, files or
network through ordinary means. The process is killed by the parent on timeout.
"""

import builtins
import base64
import contextlib
import datetime
import io
import json
import math
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MAX_ROWS = 200
MAX_COLS = 30
MAX_TEXT = 4000
MAX_LOG = 2000

_ALLOWED = (
    "abs all any bool dict divmod enumerate filter float format frozenset int "
    "isinstance len list map max min pow range repr reversed round set slice "
    "sorted str sum tuple zip ValueError TypeError KeyError IndexError "
    "ZeroDivisionError AttributeError ArithmeticError Exception"
)
SAFE_BUILTINS = {name: getattr(builtins, name) for name in _ALLOWED.split() if hasattr(builtins, name)}


def _cell(value):
    if value is None or value is pd.NA:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return round(number, 10)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime.datetime, datetime.date)):
        return value.isoformat()
    return str(value)[:400]


def _table(frame):
    total_rows, total_cols = frame.shape
    view = frame.iloc[:MAX_ROWS, :MAX_COLS]
    columns = [str(col) for col in view.columns]
    rows = [[_cell(view.iloc[i, j]) for j in range(len(columns))] for i in range(len(view))]
    return {"kind": "table", "columns": columns, "rows": rows,
            "rowCount": int(len(view)), "totalRows": int(total_rows),
            "truncated": bool(total_rows > MAX_ROWS or total_cols > MAX_COLS)}


def _series_frame(series):
    name = series.name if series.name not in (None, "") else "value"
    try:
        return series.rename(name).reset_index()
    except Exception:
        return series.rename(name).to_frame()


def _answer(value):
    if isinstance(value, pd.DataFrame):
        return _table(value)
    if isinstance(value, pd.Series):
        return _table(_series_frame(value))
    if isinstance(value, (bool, np.bool_)):
        return {"kind": "text", "value": "True" if value else "False"}
    if isinstance(value, (int, float, np.number)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return {"kind": "text", "value": "No finite value to report."}
        return {"kind": "number", "value": number}
    if isinstance(value, str):
        return {"kind": "text", "value": value[:MAX_TEXT]}
    try:
        return {"kind": "text", "value": json.dumps(value, default=str)[:MAX_TEXT]}
    except (TypeError, ValueError):
        return {"kind": "text", "value": str(value)[:MAX_TEXT]}


def _png(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


def main():
    request = json.loads(sys.stdin.read())
    frame = pd.read_csv(request["data"])
    namespace = {"df": frame, "pd": pd, "np": np, "plt": plt}
    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
            exec(compile(request["code"], "<ask>", "exec"), {"__builtins__": SAFE_BUILTINS}, namespace)
    except Exception as exc:  # noqa: BLE001 - the failure is the answer
        message = f"{type(exc).__name__}: {exc}"[:600]
        print(json.dumps({"ok": True, "answer": {"kind": "error", "message": message}}, ensure_ascii=True))
        return

    result = namespace.get("result")
    figure = namespace.get("fig")
    if figure is None and plt.get_fignums():
        figure = plt.figure(plt.get_fignums()[-1])
    chart = None
    if isinstance(figure, plt.Figure):
        try:
            chart = _png(figure)
        except Exception:  # noqa: BLE001 - a chart failure must not lose the table
            chart = None

    if result is None and chart is None:
        message = "The code ran but assigned no `result` and drew no figure."
        print(json.dumps({"ok": True, "answer": {"kind": "error", "message": message}}, ensure_ascii=True))
        return

    answer = _answer(result) if result is not None else {"kind": "text", "value": "Chart generated."}
    log = captured.getvalue()[:MAX_LOG]
    print(json.dumps({"ok": True, "answer": answer, "chart": chart, "log": log}, ensure_ascii=True))


if __name__ == "__main__":
    main()
