"""Export the configured pipeline as a runnable Python script or notebook.

The point of this module is that the tedious part of an analysis — reading the
file, deduplicating, deciding what to do about gaps and outliers, building a
train/test split, remembering the encoding steps — is already written down. The
export is deliberately free of any DataPilot import: plain pandas, plus
scikit-learn when the model stage is included, so the reader can drop it into
their own project, edit it, and run it.

Every generator records the before/after accounting that the studio itself
measured, in the artifact's own header. That makes the export checkable: run it
and the numbers must match, or the two disagree and the studio is the one to
re-examine.
"""

import datetime
import json
import re

from studio.analysis import MISSING_STRATEGIES, OUTLIER_STRATEGIES, prepare_data

SCOPES = ("clean", "pipeline")
FORMATS = ("py", "ipynb")

MISSING_LABELS = {
    "flag": "keep gaps and flag them",
    "drop": "drop any row with an empty cell",
    "fill-mean": "fill numeric gaps with the column mean",
    "fill-median": "fill numeric gaps with the column median",
    "fill-mode": "fill gaps with the most frequent value",
}
OUTLIER_LABELS = {
    "keep": "keep extreme values",
    "clip": "clip to the 1.5x IQR fence",
    "drop": "drop rows outside the 1.5x IQR fence",
}

_PY_IMPORTS = """import argparse
from pathlib import Path

import numpy as np
import pandas as pd"""

_MODEL_IMPORTS = """import time

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler"""

_LOAD = '''def load_csv(path: Path) -> pd.DataFrame:
    """Read the CSV, treating infinities as missing values."""
    frame = pd.read_csv(path)
    return frame.replace([np.inf, -np.inf], np.nan)


def numeric_columns(frame: pd.DataFrame) -> list:
    """Column names pandas considers numeric — the studio uses the same test."""
    return frame.select_dtypes(include="number").columns.tolist()
'''

_ACCOUNTING = '''def outlier_mask(frame: pd.DataFrame) -> pd.Series:
    """Rows holding at least one value outside the IQR fence.

    A value is extreme when it sits below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR.
    A row counts once, however many of its columns are extreme.
    """
    mask = pd.Series(False, index=frame.index)
    for column in numeric_columns(frame):
        values = frame[column].dropna()
        if len(values) < 4 or values.nunique() < 2:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        mask |= (frame[column] < q1 - IQR_FENCE * iqr) | (frame[column] > q3 + IQR_FENCE * iqr)
    return mask & frame.select_dtypes(include="number").notna().any(axis=1)


def account(frame: pd.DataFrame) -> dict:
    """The five counts the studio reports before and after a pass."""
    return {
        "rows": len(frame),
        "cells": int(frame.size),
        "missing": int(frame.isna().sum().sum()),
        "duplicates": int(frame.duplicated().sum()),
        "outlierRows": int(outlier_mask(frame).sum()),
    }
'''

_DUPLICATES = '''def drop_duplicate_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove rows that repeat an earlier row exactly."""
    if not DUPLICATES:
        print("  duplicates: left in place")
        return frame
    removed = int(frame.duplicated().sum())
    if removed:
        frame = frame.drop_duplicates().reset_index(drop=True)
    print(f"  duplicates: {removed:,} row(s) removed")
    return frame
'''

_MISSING = '''def resolve_missing(frame: pd.DataFrame, strategy: str = MISSING_STRATEGY) -> pd.DataFrame:
    """Apply the chosen missing-value strategy to every column that needs it.

    "flag" deliberately changes nothing: the gaps stay visible so the decision
    about each column is yours, not the script's.
    """
    found = int(frame.isna().sum().sum())
    if strategy == "flag" or not found:
        print(f"  missing values: {found:,} left in place")
        return frame
    if strategy == "drop":
        frame = frame.dropna().reset_index(drop=True)
    elif strategy in ("fill-mean", "fill-median"):
        how = "mean" if strategy == "fill-mean" else "median"
        for column in numeric_columns(frame):
            frame[column] = frame[column].fillna(getattr(frame[column], how)())
    elif strategy == "fill-mode":
        for column in frame.columns:
            modes = frame[column].dropna().mode(dropna=True)
            if not modes.empty:
                frame[column] = frame[column].fillna(modes.iloc[0])
    else:
        raise ValueError(f"Unknown missing-value strategy: {strategy}")
    print(f"  missing values: {found:,} -> {int(frame.isna().sum().sum()):,}")
    return frame
'''

_OUTLIERS = '''def resolve_outliers(frame: pd.DataFrame, strategy: str = OUTLIER_STRATEGY) -> pd.DataFrame:
    """Keep, clip, or drop the values that sit outside the IQR fence."""
    if strategy not in ("keep", "clip", "drop"):
        raise ValueError(f"Unknown outlier strategy: {strategy}")
    mask = outlier_mask(frame)
    extreme = int(mask.sum())
    if strategy == "keep" or not extreme:
        print(f"  outliers: {extreme:,} row(s) outside the fence, untouched")
        return frame
    if strategy == "drop":
        frame = frame[~mask].reset_index(drop=True)
    else:
        for column in numeric_columns(frame):
            values = frame[column].dropna()
            if len(values) < 4 or values.nunique() < 2:
                continue
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr == 0:
                continue
            frame[column] = frame[column].clip(q1 - IQR_FENCE * iqr, q3 + IQR_FENCE * iqr)
    print(f"  outliers: {extreme:,} row(s) "
          f"{'removed' if strategy == 'drop' else 'brought within the fence'}")
    return frame
'''

_SCALE = '''def standardize(frame: pd.DataFrame) -> pd.DataFrame:
    """Center numeric columns on zero with unit variance.

    Population standard deviation (ddof=0), which is what the studio's
    standardize option applies. Every numeric column is in scope, including a
    numeric target — drop it from the frame before this call if you would
    rather not scale what you are predicting.
    """
    if not STANDARDIZE:
        print("  scaling: off")
        return frame
    columns = numeric_columns(frame)
    for column in columns:
        values = frame[column]
        std = values.std(ddof=0)
        frame[column] = 0.0 if not std or pd.isna(std) else (values - values.mean()) / std
    print(f"  scaling: {len(columns)} numeric column(s) standardized")
    return frame
'''

_MODEL = '''def build_preprocessor(numeric, categorical):
    """Impute and scale the numbers, impute and one-hot encode the categories."""
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric),
        ("category", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                               ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])


def candidate_models(task: str):
    """One naive baseline and two real candidates, exactly as the studio runs them."""
    if task == "classification":
        return [
            ("Baseline", DummyClassifier(strategy="most_frequent")),
            ("Logistic regression", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ("Random forest", RandomForestClassifier(n_estimators=60, max_depth=10,
                                                     random_state=RANDOM_STATE, n_jobs=1)),
        ]
    return [
        ("Baseline", DummyRegressor()),
        ("Ridge regression", Ridge(alpha=1, solver="lsqr")),
        ("Random forest", RandomForestRegressor(n_estimators=60, max_depth=10,
                                                random_state=RANDOM_STATE, n_jobs=1)),
    ]


def compare_models(frame: pd.DataFrame, target: str = TARGET, task: str = TASK):
    """Three candidates against a naive baseline, scored on held-out rows.

    The split happens before any cleaning of the features, so the held-out rows
    are never used to fit an imputer, a scaler, or an encoder. That ordering is
    the whole reason the numbers are worth anything.
    """
    data = frame.dropna(subset=[target]).head(MAX_LABELED_ROWS).copy()
    if len(data) < 30 or data[target].nunique() < 2:
        raise ValueError("Model comparison needs at least 30 labeled rows and two "
                         "distinct target values.")
    y = data.pop(target)
    if task == "auto":
        task = "classification" if not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 10 else "regression"
    if task == "regression" and not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Regression needs a numeric target.")
    if task == "classification":
        y = y.astype(str)

    excluded = [c for c in data if data[c].isna().all() or data[c].nunique() <= 1 or
                (not pd.api.types.is_numeric_dtype(data[c]) and data[c].nunique() > 40)]
    features = data.drop(columns=excluded)
    if features.shape[1] == 0:
        raise ValueError("No usable features remain. Add numeric or low-cardinality "
                         "categorical columns.")
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in features if c not in numeric]
    for column in categorical:
        features[column] = features[column].map(lambda v: str(v) if pd.notna(v) else np.nan)

    X_train, X_test, y_train, y_test = train_test_split(
        features, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=y if task == "classification" else None)

    results, fitted = [], {}
    for name, estimator in candidate_models(task):
        pipeline = Pipeline([("prepare", clone(build_preprocessor(numeric, categorical))),
                             ("model", estimator)])
        started = time.perf_counter()
        pipeline.fit(X_train, y_train)
        predicted = pipeline.predict(X_test)
        score = accuracy_score(y_test, predicted) if task == "classification" else r2_score(y_test, predicted)
        results.append((name, float(score), round(time.perf_counter() - started, 3)))
        fitted[name] = pipeline
    results.sort(key=lambda row: row[1], reverse=True)

    metric = "accuracy" if task == "classification" else "R2"
    print(f"  {task}: {metric} on {len(X_test):,} held-out rows, predicting {target!r}")
    for name, score, seconds in results:
        print(f"    {name:<22} {score:.3f}   {seconds:>5.2f}s")
    if excluded:
        print(f"  excluded as unusable: {', '.join(excluded[:8])}"
              f"{' and %d more' % (len(excluded) - 8) if len(excluded) > 8 else ''}")

    winner = fitted[results[0][0]]
    importance = permutation_importance(
        winner, X_test, y_test, n_repeats=3, random_state=RANDOM_STATE,
        scoring="accuracy" if task == "classification" else "r2",
        max_samples=min(300, len(X_test)))
    ranked = sorted(zip(features.columns, importance.importances_mean),
                    key=lambda pair: pair[1], reverse=True)
    print("  what the winner leaned on (permutation importance on held-out rows):")
    for name, value in ranked[:8]:
        print(f"    {name:<24} {value:+.3f}")
    print("  Exploratory result on one fixed split, not a production validation.")
    return results
'''

_RUN = '''frame = load_csv(CSV_PATH)
before = account(frame)
print(f"  {before['rows']:,} rows x {len(frame.columns)} columns")

frame = drop_duplicate_rows(frame)
frame = resolve_missing(frame)
frame = resolve_outliers(frame)
frame = standardize(frame)

after = account(frame)
print("\\nAccounting")
print(f"  {'':<16}{'before':>9}{'after':>9}")
for label in ("rows", "cells", "missing", "duplicates", "outlierRows"):
    print(f"  {label:<16}{before[label]:>9,}{after[label]:>9,}")'''

_MAIN = '''def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the pipeline exported from DataPilot Studio.")
    parser.add_argument("--csv", default=str(CSV_PATH), help="path to the source CSV")
    parser.add_argument("--out", default=None,
                        help="write the prepared copy to this path as CSV")
    args = parser.parse_args(argv)

    path = Path(args.csv)
    if not path.exists():
        parser.error(f"{path} was not found. Pass --csv <file>.")

    print(f"Reading {path}")
    frame = load_csv(path)
    before = account(frame)
    print(f"  {before['rows']:,} rows x {len(frame.columns)} columns")

    frame = drop_duplicate_rows(frame)
    frame = resolve_missing(frame)
    frame = resolve_outliers(frame)
    frame = standardize(frame)

    after = account(frame)
    print("\\nAccounting")
    print(f"  {'':<16}{'before':>9}{'after':>9}")
    for label in ("rows", "cells", "missing", "duplicates", "outlierRows"):
        print(f"  {label:<16}{before[label]:>9,}{after[label]:>9,}")

    if args.out:
        frame.to_csv(args.out, index=False)
        print(f"\\nWrote {args.out}")
{MODEL_CALL}
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _literal(value):
    """A Python literal for a value that came from a JSON payload."""
    if isinstance(value, bool):
        return "True" if value else "False"
    return json.dumps(str(value))


def slug(text):
    """A short, safe file-name stem for the exported artifact."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")
    return (cleaned[:40].strip("-") or "dataset")


def _settings(config):
    """Module-level constants: the only place the studio's answers are written down."""
    lines = [
        "# --- what you chose in the studio ---------------------------------------",
        "CSV_PATH = Path(%s)" % _literal(config["filename"]),
        "DUPLICATES = %s" % _literal(config["duplicates"]),
        "MISSING_STRATEGY = %s" % _literal(config["missing"]),
        "OUTLIER_STRATEGY = %s" % _literal(config["outliers"]),
        "STANDARDIZE = %s" % _literal(config["scale"]),
        "# The fence a value has to clear to count as extreme: Q1 - k x IQR, Q3 + k x IQR.",
        "IQR_FENCE = 1.5",
    ]
    if config["scope"] == "pipeline":
        lines += [
            "",
            "# --- model stage ---------------------------------------------------------",
            "TARGET = %s" % _literal(config["target"]),
            "TASK = %s" % _literal(config["task"]),  # auto | classification | regression
            "TEST_SIZE = 0.25",
            "RANDOM_STATE = 42",
            "MAX_LABELED_ROWS = 10_000",
        ]
    return "\n".join(lines)


def _sections(config):
    """The script, one named step at a time. The notebook is built from the same list."""
    sections = [
        ("Settings", _settings(config)),
        ("Load the file", _LOAD),
        ("Accounting helpers", _ACCOUNTING),
        ("Drop duplicate rows", _DUPLICATES),
        ("Handle missing values", _MISSING),
        ("Handle outliers", _OUTLIERS),
        ("Scale numeric columns", _SCALE),
    ]
    if config["scope"] == "pipeline":
        sections.append(("Compare models", _MODEL))
    return sections


def _accounting_block(before, after):
    lines = ["    %-18s%9s%9s" % ("", "before", "after")]
    for label in ("rows", "cells", "missing", "duplicates", "outlierRows"):
        lines.append("    %-18s%9s%9s" % (label, format(before[label], ","), format(after[label], ",")))
    return lines


def _preamble(config, measured):
    """The human-readable header: what was exported, and what the studio measured."""
    chosen = [
        "duplicates %s" % ("removed" if config["duplicates"] else "kept"),
        "missing values: %s" % MISSING_LABELS[config["missing"]],
        "outliers: %s" % OUTLIER_LABELS[config["outliers"]],
        "standardize: %s" % ("yes" if config["scale"] else "no"),
    ]
    if config["scope"] == "pipeline":
        chosen.append("model: predict %s (%s)" % (config["target"], config["task"]))
    return {
        "subject": ("the full pipeline — import, clean, then compare models"
                    if config["scope"] == "pipeline"
                    else "the cleaning pass you configured"),
        "lines": [
            "Dataset    : %s" % config["filename"],
            "Source     : %s" % ("the synthetic retail sample (generated in-process, not a real file)"
                                 if config["demo"] else "a CSV you imported"),
            "Shape      : %s rows x %s columns" % (format(config["rows"], ","), config["columns"]),
            "Exported   : %s" % config["exported"],
            "Options    : %s" % "; ".join(chosen),
        ],
        "accounting": _accounting_block(measured["before"], measured["after"]),
    }


def python_script(config, measured):
    """The whole thing as one runnable file."""
    pre = _preamble(config, measured)
    head = ['"""DataPilot Studio export — %s.' % pre["subject"], ""]
    head += pre["lines"]
    head += ["", "Plain pandas%s, with no DataPilot import and no network call." %
             (" and scikit-learn" if config["scope"] == "pipeline" else "")]
    head += ["", "Studio measured this pass on exactly these options:", ""]
    head += pre["accounting"]
    head += ["", "Run this file and the accounting it prints must match that table. If it",
             "does not, the script and the studio disagree — re-check the studio.",
             "", "Usage:",
             "    python %s --csv %s" % (config["stem"] + ".py", config["filename"]),
             '"""']

    model_call = "    compare_models(frame, TARGET, TASK)\n" if config["scope"] == "pipeline" else ""
    imports = _PY_IMPORTS + ("\n\n" + _MODEL_IMPORTS if config["scope"] == "pipeline" else "")
    steps = "\n\n\n".join(code.rstrip("\n") for _, code in _sections(config)[1:])
    main = _MAIN.replace("{MODEL_CALL}\n", model_call).rstrip("\n")
    return "\n".join(head) + "\n\n" + imports + "\n\n\n" + _settings(config) + \
        "\n\n\n" + steps + "\n\n\n" + main + "\n"


def notebook(config, measured):
    """The same steps as cells, plus a final cell that runs them in order."""
    pre = _preamble(config, measured)
    markdown = ["# DataPilot Studio export — %s" % pre["subject"], ""]
    markdown += ["- " + line.strip() if not line.startswith(" ") else line for line in pre["lines"]]
    markdown += ["", "Plain pandas%s, with no DataPilot import and no network call." %
                 (" and scikit-learn" if config["scope"] == "pipeline" else ""),
                 "", "The studio measured this pass on exactly these options:", "",
                 "```text"] + pre["accounting"] + ["```", "",
                 "Run the notebook and the accounting it prints must match that table. If it does not, "
                 "the notebook and the studio disagree — re-check the studio."]

    cells = [{"cell_type": "markdown", "metadata": {}, "source": "\n".join(markdown).splitlines(keepends=True)}]
    for title, code in _sections(config):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": ["## " + title]})
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                      "outputs": [], "source": code.splitlines(keepends=True)})
    run = _RUN + ("\n\ncompare_models(frame, TARGET, TASK)" if config["scope"] == "pipeline" else "") + "\n\nframe.head()"
    cells.append({"cell_type": "markdown", "metadata": {}, "source": ["## Run it", "",
                 "The same steps, top to bottom. Point `CSV_PATH` at your file and run all cells."]})
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": run.splitlines(keepends=True)})
    document = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "file_extension": ".py",
                              "mimetype": "text/x-python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(document, indent=1) + "\n"


def resolve(payload, df):
    """Validate an /api/export request into the config every generator shares."""
    scope = payload.get("scope") or "clean"
    if scope not in SCOPES:
        raise ValueError("Choose what to export: the cleaning pass, or the full pipeline.")
    missing = payload.get("missing", "flag")
    outliers = payload.get("outliers", "keep")
    if missing not in MISSING_STRATEGIES:
        raise ValueError("Choose a missing-value strategy: flag, drop, fill-mean, fill-median, or fill-mode.")
    if outliers not in OUTLIER_STRATEGIES:
        raise ValueError("Choose an outlier strategy: keep, clip, or drop.")
    name = str(payload.get("name") or ("retail-performance.csv" if payload.get("csv") is None
                                       else "dataset.csv"))[:180]
    config = {
        "scope": scope,
        "filename": name,
        "demo": payload.get("csv") is None,
        "duplicates": payload.get("duplicates", True) is not False,
        "missing": missing,
        "outliers": outliers,
        "scale": bool(payload.get("scale")),
        "rows": len(df),
        "columns": len(df.columns),
        "exported": datetime.datetime.now().strftime("%d %b %Y, %H:%M"),
        "stem": "datapilot-%s-%s" % (slug(name.replace(".csv", "").replace(".CSV", "")),
                                     "pipeline" if scope == "pipeline" else "cleaning"),
    }
    if scope == "pipeline":
        target = payload.get("target")
        task = payload.get("task", "auto")
        if not target or target not in df.columns:
            raise ValueError("Choose a target column to export a full pipeline, "
                             "or export the cleaning pass instead.")
        if task not in ("auto", "classification", "regression"):
            raise ValueError("Choose automatic, classification, or regression.")
        config["target"] = target
        config["task"] = task
    return config


def export(payload, df):
    """Build the requested artifact, measured against a real run of the same options."""
    config = resolve(payload, df)
    artifact = payload.get("format") or "py"
    if artifact not in FORMATS:
        raise ValueError("Choose a Python script (.py) or a notebook (.ipynb).")
    measured = prepare_data(df, payload)
    if artifact == "ipynb":
        content = notebook(config, measured)
        media = "application/x-ipynb+json"
    else:
        content = python_script(config, measured)
        media = "text/x-python"
    return {
        "filename": config["stem"] + "." + artifact,
        "mediaType": media,
        "content": content,
        "scope": config["scope"],
        "before": measured["before"],
        "after": measured["after"],
        "steps": measured["steps"],
    }
