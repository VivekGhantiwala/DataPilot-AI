"""Reproducible dataset profiling and honest, held-out model comparisons."""

import datetime
import io
import json
import math
import threading
import time
import uuid
from collections import OrderedDict

import numpy as np
import pandas as pd

MAX_ROWS = 50_000
MAX_COLUMNS = 80


def demo_data():
    """A deterministic, explicitly synthetic retail dataset; no network needed."""
    rng = np.random.default_rng(42)
    n = 2400
    dates = pd.date_range("2025-01-01", "2025-12-31", periods=n)
    category = rng.choice(["Technology", "Furniture", "Office supplies", "Lifestyle"], n, p=[.38, .27, .21, .14])
    units = rng.integers(1, 9, n)
    base = pd.Series(category).map({"Technology": 185, "Furniture": 125, "Office supplies": 42, "Lifestyle": 75}).to_numpy()
    revenue = (base * units * rng.uniform(.75, 1.25, n) * (1 + dates.month.to_numpy() / 25)).round(2)
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "category": category,
        "region": rng.choice(["North", "South", "East", "West"], n),
        "channel": rng.choice(["Online", "Retail", "Partner"], n, p=[.55, .3, .15]),
        "units": units,
        "revenue": revenue,
        "profit": (revenue * rng.uniform(.12, .38, n)).round(2),
        "customer_rating": np.clip(rng.normal(4.2, .6, n), 1, 5).round(1),
    })
    df.loc[rng.choice(n, 36, replace=False), "customer_rating"] = np.nan
    return df


def load_data(payload):
    csv = payload.get("csv")
    if csv is None:
        return demo_data()
    if not isinstance(csv, str) or not csv.strip():
        raise ValueError("Choose a CSV file with a header and at least one data row.")
    try:
        df = pd.read_csv(io.StringIO(csv), nrows=MAX_ROWS + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as exc:
        raise ValueError("This file could not be read. Use a UTF-8 CSV with consistent columns.") from exc
    if df.empty or len(df) > MAX_ROWS or len(df.columns) > MAX_COLUMNS:
        raise ValueError(f"Use a non-empty CSV with up to {MAX_ROWS:,} rows and {MAX_COLUMNS} columns.")
    if any(len(str(col)) > 120 for col in df.columns):
        raise ValueError("Column names must be 120 characters or fewer.")
    return df.replace([np.inf, -np.inf], np.nan)


def json_safe(value):
    """Recursively convert numpy and pandas values into strict JSON types.

    A dataframe preview carries numpy scalars and pandas Timestamps, neither of
    which the standard encoder accepts; missing values must become null rather
    than the NaN token, which is not valid JSON.
    """
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, str):
        return value
    if isinstance(value, (datetime.datetime, datetime.date, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, (datetime.timedelta, pd.Timedelta)):
        return str(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def clean_json(value):
    """Convert numpy values and missing values into strict, browser-safe JSON."""
    return json.loads(json.dumps(json_safe(value), allow_nan=False))


def profile(df, payload=None):
    payload = payload or {}
    numeric = df.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in df.columns if c not in numeric]
    date_col = None
    parsed_dates = None
    for col in categorical:
        if any(word in col.lower() for word in ["date", "time", "month"]):
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() > .8:
                date_col, parsed_dates = col, parsed
                break
    categories = [c for c in categorical if c != date_col and 1 < df[c].nunique() <= 30]
    group_col = payload.get("group") or next((c for c in categories if c == "category"), categories[0] if categories else None)
    if group_col is not None and group_col not in categories:
        raise ValueError("Choose a categorical column with 2 to 30 distinct values.")
    metric = payload.get("metric") or next((c for c in numeric if c.lower() == "revenue"), numeric[0] if numeric else None)
    if metric is not None and metric not in numeric:
        raise ValueError("Choose a numeric measure from the dataset.")
    source_rows = len(df)
    group_values = sorted(df[group_col].dropna().astype(str).unique().tolist()) if group_col else []
    if payload.get("segment") and group_col:
        df = df[df[group_col].astype(str) == str(payload["segment"])].copy()
    if df.empty:
        raise ValueError("No rows match this filter. Try another segment.")
    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    completeness = round(100 * (1 - missing / df.size), 1)
    unique_rows = round(100 * (1 - duplicates / len(df)), 1)
    series = []
    trend = None
    if metric and date_col:
        grouped = df.assign(_period=parsed_dates.loc[df.index].dt.to_period("M").astype(str)).groupby("_period")[metric].sum()
        series = [{"label": k, "value": float(v)} for k, v in grouped.items()]
        if len(grouped) > 1 and grouped.iloc[-2] != 0:
            trend = round(100 * (grouped.iloc[-1] / grouped.iloc[-2] - 1), 1)
    elif metric:
        values = df[metric].dropna()
        if not values.empty:
            counts, edges = np.histogram(values, bins=min(16, max(1, values.nunique())))
            series = [{"label": f"{edges[i]:,.1f}–{edges[i+1]:,.1f}", "value": int(counts[i])} for i in range(len(counts))]
    breakdown = []
    if group_col:
        grouped = df.groupby(group_col)[metric].sum() if metric else df.groupby(group_col).size()
        breakdown = [{"label": str(k), "value": float(v)} for k, v in grouped.sort_values(ascending=False).items()]
    columns = []
    for col in df.columns:
        values = df[col]
        columns.append({"name": col, "type": "date" if col == date_col else "number" if col in numeric else "text",
                        "missing": int(values.isna().sum()), "unique": int(values.nunique()),
                        "mean": float(values.mean()) if col in numeric and values.notna().any() else None})
    insights = []
    if breakdown:
        total = sum(x["value"] for x in breakdown)
        best = breakdown[0]
        if total > 0 and all(x["value"] >= 0 for x in breakdown):
            insights.append({"kind": "opportunity", "title": f"{best['label']} leads the mix",
                             "body": f"It accounts for {best['value'] / total * 100:.1f}% of {'total ' + metric if metric else 'rows'}. Compare the other segments before allocating resources.", "tag": "Segment analysis"})
    if trend is not None:
        insights.append({"kind": "trend", "title": f"{metric.replace('_', ' ').capitalize()} {'grew' if trend >= 0 else 'declined'} {abs(trend):.1f}%",
                         "body": "The latest month compared with the previous month. Partial months and seasonality can affect this comparison.", "tag": "Period comparison"})
    if missing:
        worst = max(columns, key=lambda c: c["missing"])
        insights.append({"kind": "quality", "title": f"{missing:,} missing values to review",
                         "body": f"{worst['name']} has {worst['missing']:,} missing values. Review the source or impute within your training pipeline.", "tag": "Data quality"})
    if len(numeric) >= 2:
        corr = df[numeric[:16]].corr()
        pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr) for b in list(corr)[i+1:] if pd.notna(corr.loc[a, b])]
        if pairs:
            a, b, val = max(pairs, key=lambda x: abs(x[2]))
            insights.append({"kind": "relationship", "title": f"{a.replace('_', ' ')} × {b.replace('_', ' ')}",
                             "body": f"The strongest numeric relationship has Pearson r = {val:.2f}. Correlation describes association, not causation; check for target leakage before modeling.", "tag": "Pattern detection"})
    if duplicates:
        insights.append({"kind": "quality", "title": f"{duplicates:,} duplicate rows found", "body": "Check whether identical records are valid repeated observations before removing them.", "tag": "Data quality"})
    if not insights:
        insights.append({"kind": "quality", "title": "A clean starting point", "body": "No missing cells or duplicate rows were detected. Check the column definitions and business context before modeling.", "tag": "Data quality"})
    sample = df.head(500)
    corr_cols = numeric[:10]
    correlation = df[corr_cols].corr().round(3) if corr_cols else pd.DataFrame()
    return clean_json({
        "name": str(payload.get("name") or "Retail performance.csv")[:180], "demo": payload.get("csv") is None,
        "rows": len(df), "sourceRows": source_rows, "columnCount": len(df.columns), "missing": missing,
        "duplicates": duplicates, "completeness": completeness, "uniqueRows": unique_rows,
        "numeric": numeric, "categories": categories, "group": group_col, "groupValues": group_values,
        "metric": metric, "dateColumn": date_col, "total": float(df[metric].sum()) if metric else None,
        "average": float(df[metric].mean()) if metric else None, "trend": trend,
        "series": series, "breakdown": breakdown, "columns": columns, "insights": insights,
        "preview": sample.astype(object).where(pd.notna(sample), None).to_dict("records"),
        "correlation": {"columns": corr_cols, "values": correlation.values.tolist()},
        "range": f"{parsed_dates.loc[df.index].min():%b %d, %Y} — {parsed_dates.loc[df.index].max():%b %d, %Y}" if date_col else "All observations",
    })


MISSING_STRATEGIES = ("flag", "drop", "fill-mean", "fill-median", "fill-mode")
OUTLIER_STRATEGIES = ("keep", "clip", "drop")


def prepare_data(df, payload=None):
    """Run a transparent cleaning pass and report every change as before/after counts.

    Profiling always describes the raw upload; this endpoint describes what a
    cleaning pass WOULD produce, so the two can be compared side by side. Only
    pandas transformations are used, and every step is reported, never hidden.
    """
    payload = payload or {}
    missing = payload.get("missing", "flag")
    outliers = payload.get("outliers", "keep")
    if missing not in MISSING_STRATEGIES:
        raise ValueError("Choose a missing-value strategy: flag, drop, fill-mean, fill-median, or fill-mode.")
    if outliers not in OUTLIER_STRATEGIES:
        raise ValueError("Choose an outlier strategy: keep, clip, or drop.")
    if len(df) < 2:
        raise ValueError("Preprocessing needs at least two rows to be meaningful.")

    data = df.copy()
    numeric = data.select_dtypes(include="number").columns.tolist()

    def outlier_mask(frame):
        mask = pd.Series(False, index=frame.index)
        for col in frame.select_dtypes(include="number").columns:
            values = frame[col].dropna()
            if len(values) < 4 or values.nunique() < 2:
                continue
            q1, q3 = values.quantile([.25, .75])
            iqr = q3 - q1
            if iqr == 0:
                continue
            mask |= (frame[col] < q1 - 1.5 * iqr) | (frame[col] > q3 + 1.5 * iqr)
        return mask & frame.select_dtypes(include="number").notna().any(axis=1)

    def snapshot(frame):
        return {"rows": len(frame), "cells": int(frame.size),
                "missing": int(frame.isna().sum().sum()),
                "duplicates": int(frame.duplicated().sum()),
                "outlierRows": int(outlier_mask(frame).sum())}

    before = snapshot(data)
    steps = []

    if payload.get("duplicates", True):
        removed = int(data.duplicated().sum())
        if removed:
            data = data.drop_duplicates().reset_index(drop=True)
        steps.append({"id": "duplicates", "label": "Duplicate rows removed" if removed else "Duplicate scan (none found)",
                      "detail": f"{removed:,} row{'s' if removed != 1 else ''} matched an earlier row exactly." if removed
                      else "No row repeated another one in full."})

    column_report = {}
    for col in data.columns:
        values = data[col]
        entry = {"name": col, "missingBefore": int(values.isna().sum()),
                 "minBefore": float(values.min()) if col in numeric and values.notna().any() else None,
                 "maxBefore": float(values.max()) if col in numeric and values.notna().any() else None}
        column_report[col] = entry

    filled_notes = []
    if missing == "drop":
        dropped = int(data.isna().any(axis=1).sum())
        if dropped:
            data = data.dropna().reset_index(drop=True)
        steps.append({"id": "missing", "label": "Rows with gaps removed" if dropped else "Missing-value scan (none found)",
                      "detail": f"{dropped:,} row{'s' if dropped != 1 else ''} dropped because any cell was empty." if dropped
                      else "No row contained a missing cell."})
    elif missing in ("fill-mean", "fill-median"):
        how = "mean" if missing == "fill-mean" else "median"
        for col in numeric:
            gaps = int(data[col].isna().sum())
            if not gaps:
                continue
            data[col] = data[col].fillna(data[col].mean() if how == "mean" else data[col].median())
            filled_notes.append(f"{col} — {gaps:,} gap{'s' if gaps != 1 else ''} filled with the column {how}")
        steps.append({"id": "missing", "label": f"Numeric gaps filled with the column {how}" if filled_notes else "Missing-value scan (none found)",
                      "detail": "; ".join(filled_notes) if filled_notes else "No numeric column contained a missing cell."})
    elif missing == "fill-mode":
        for col in data.columns:
            gaps = int(data[col].isna().sum())
            if not gaps:
                continue
            modes = data[col].dropna().mode(dropna=True)
            if modes.empty:
                continue
            data[col] = data[col].fillna(modes.iloc[0])
            filled_notes.append(f"{col} — {gaps:,} gap{'s' if gaps != 1 else ''} filled with the most frequent value")
        steps.append({"id": "missing", "label": "Gaps filled with the most frequent value" if filled_notes else "Missing-value scan (none found)",
                      "detail": "; ".join(filled_notes) if filled_notes else "No column contained a missing cell."})
    else:
        worst = max((column_report[c]["missingBefore"] for c in data.columns), default=0)
        steps.append({"id": "missing", "label": "Missing values kept and flagged" if worst else "Missing-value scan (none found)",
                      "detail": f"Gaps stay visible; the largest column has {worst:,}. Review the cause before modeling." if worst
                      else "No column contained a missing cell."})

    if outliers in ("clip", "drop") and numeric:
        mask = outlier_mask(data)
        count = int(mask.sum())
        if count:
            if outliers == "clip":
                for col in numeric:
                    values = data[col].dropna()
                    if len(values) < 4 or values.nunique() < 2:
                        continue
                    q1, q3 = values.quantile([.25, .75])
                    iqr = q3 - q1
                    if iqr == 0:
                        continue
                    data[col] = data[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
                steps.append({"id": "outliers", "label": "Outliers clipped to the IQR fence",
                              "detail": f"{count:,} extreme value{'s' if count != 1 else ''} across {len(numeric)} numeric columns brought within the fence, rows kept."})
            else:
                data = data[~mask].reset_index(drop=True)
                steps.append({"id": "outliers", "label": "Outlier rows removed",
                              "detail": f"{count:,} row{'s' if count != 1 else ''} outside the 1.5×IQR fence removed."})
        else:
            steps.append({"id": "outliers", "label": "Outlier scan (none found)",
                          "detail": "No numeric value sat outside the 1.5×IQR fence."})
    elif outliers != "keep":
        steps.append({"id": "outliers", "label": "Outlier scan skipped",
                      "detail": "No numeric column to scan."})
    else:
        steps.append({"id": "outliers", "label": "Outliers kept as-is",
                      "detail": "Extreme values remain; long tails are often real signal."})

    scaled = bool(payload.get("scale"))
    if scaled and numeric:
        for col in numeric:
            std = data[col].std(ddof=0)
            data[col] = 0.0 if not std or pd.isna(std) else (data[col] - data[col].mean()) / std
        steps.append({"id": "scale", "label": "Numeric columns standardized",
                      "detail": f"{len(numeric)} column{'s' if len(numeric) != 1 else ''} centered at zero with unit variance, for display and modeling."})
    elif scaled:
        steps.append({"id": "scale", "label": "Scaling skipped",
                      "detail": "No numeric column to scale."})

    if data.empty:
        raise ValueError("This cleaning pass removed every row. Choose gentler options.")

    after = snapshot(data)
    columns = []
    for col in data.columns:
        entry = column_report[col]
        values = data[col]
        is_num = col in numeric
        changed = entry["missingBefore"] != int(values.isna().sum()) or (
            is_num and entry["minBefore"] is not None and
            (abs(float(values.min()) - entry["minBefore"]) > 1e-9 or abs(float(values.max()) - entry["maxBefore"]) > 1e-9))
        columns.append({"name": col, "missingBefore": entry["missingBefore"], "missingAfter": int(values.isna().sum()),
                        "minBefore": entry["minBefore"], "maxBefore": entry["maxBefore"],
                        "minAfter": float(values.min()) if is_num and values.notna().any() else None,
                        "maxAfter": float(values.max()) if is_num and values.notna().any() else None,
                        "changed": bool(changed)})

    return clean_json({
        "name": str(payload.get("name") or "Retail performance.csv")[:180], "demo": payload.get("csv") is None,
        "before": before, "after": after, "columns": columns, "steps": steps,
        "preview": data.head(500).astype(object).where(pd.notna(data.head(500)), None).to_dict("records"),
        "columnNames": list(data.columns),
        "note": "Cleaning is described, never destructive: profiling and the raw preview keep describing the uploaded file. "
                "This pass shows what a prepared copy would look like; download it if it reads right. "
                "Imputation and clipping change distributions — re-run the model comparison on the cleaned copy if you adopt it.",
    })


def _candidate_models(task):
    """The shortlist behind every Studio comparison.

    Deliberately modest estimators with ``n_jobs=1``: this runs inside one
    request on a laptop, so wall-clock matters more than the last decimal of
    accuracy. XGBoost joins only when the optional dependency imports.
    """
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

    if task == "classification":
        models = [
            ("Logistic regression", LogisticRegression(max_iter=1000, random_state=42)),
            ("Random forest", RandomForestClassifier(n_estimators=60, max_depth=10, random_state=42, n_jobs=1)),
            ("Extra trees", ExtraTreesClassifier(n_estimators=60, max_depth=12, random_state=42, n_jobs=1)),
            ("Gradient boosting", HistGradientBoostingClassifier(max_iter=160, min_samples_leaf=5, random_state=42)),
            ("KNN", KNeighborsClassifier(n_neighbors=7)),
            ("Naive Bayes", GaussianNB()),
        ]
        try:
            from xgboost import XGBClassifier

            models.append(("XGBoost", XGBClassifier(
                n_estimators=140, max_depth=4, learning_rate=0.08, subsample=0.9,
                colsample_bytree=0.9, random_state=42, n_jobs=1,
                tree_method="hist", eval_metric="logloss")))
        except Exception:  # pragma: no cover - optional dependency
            pass
    else:
        models = [
            ("Ridge regression", Ridge(alpha=1, solver="lsqr")),
            ("ElasticNet", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000, random_state=42)),
            ("Random forest", RandomForestRegressor(n_estimators=60, max_depth=10, random_state=42, n_jobs=1)),
            ("Extra trees", ExtraTreesRegressor(n_estimators=60, max_depth=12, random_state=42, n_jobs=1)),
            ("Gradient boosting", HistGradientBoostingRegressor(max_iter=160, min_samples_leaf=5, random_state=42)),
            ("KNN", KNeighborsRegressor(n_neighbors=7)),
        ]
        try:
            from xgboost import XGBRegressor

            models.append(("XGBoost", XGBRegressor(
                n_estimators=140, max_depth=4, learning_rate=0.08, subsample=0.9,
                colsample_bytree=0.9, random_state=42, n_jobs=1, tree_method="hist")))
        except Exception:  # pragma: no cover - optional dependency
            pass
    return models


_MODEL_CACHE = OrderedDict()
_MODEL_LOCK = threading.Lock()
_MODEL_CACHE_MAX = 4


def _remember_model(pipeline, encoder, task, features):
    """Keep the fitted winner in memory so rows can be scored without refitting."""
    token = uuid.uuid4().hex
    with _MODEL_LOCK:
        _MODEL_CACHE[token] = {"pipeline": pipeline, "encoder": encoder, "task": task, "features": features}
        while len(_MODEL_CACHE) > _MODEL_CACHE_MAX:
            _MODEL_CACHE.popitem(last=False)
    return token


def _identifier_columns(df):
    """Columns that number the rows rather than describe them.

    A unique, strictly rising integer is a row counter under any name; a name
    like ``id`` or ``customer_id`` is one even when the numbers skip. Both hurt:
    trees use them as arbitrary split points and nearest-neighbour models treat
    them as distance, so predictions move when an unrelated row is inserted.
    """
    labels = {"id", "index", "idx", "rowid", "row_id", "unnamed: 0", "unnamed_0"}
    found = []
    for name in df.columns:
        col = df[name]
        if not pd.api.types.is_integer_dtype(col) or col.isna().any():
            continue
        if col.nunique() != len(col):
            continue
        steps = np.diff(col.to_numpy())
        sequential = bool((steps > 0).all() or (steps < 0).all())
        label = str(name).strip().lower()
        if sequential or label in labels or label.endswith("_id"):
            found.append(name)
    return found


def _feature_spec(X):
    """What the scoring form needs to know about each input column."""
    spec = []
    for name in X.columns:
        col = X[name]
        if pd.api.types.is_numeric_dtype(col):
            usable = col.dropna()
            spec.append({"name": name, "kind": "number",
                         "median": round(float(usable.median()), 4) if len(usable) else 0.0,
                         "minimum": round(float(usable.min()), 4) if len(usable) else 0.0,
                         "maximum": round(float(usable.max()), 4) if len(usable) else 1.0})
        else:
            counts = col.astype(str).value_counts()
            spec.append({"name": name, "kind": "category", "values": [str(v) for v in counts.index[:12]]})
    return spec


def _diagnostics(best, task, X_test, y_test, encoder):
    """What the winner got wrong, on the same held-out rows that ranked it."""
    from sklearn.metrics import confusion_matrix, mean_absolute_error, roc_auc_score
    predicted = best.predict(X_test)
    if task == "classification":
        codes = sorted(set(np.asarray(y_test).tolist()))
        names = [str(v) for v in encoder.inverse_transform(codes)]
        payload = {"kind": "classification", "labels": names,
                   "matrix": confusion_matrix(y_test, predicted, labels=codes).tolist()}
        if len(codes) == 2 and hasattr(best, "predict_proba"):
            try:
                payload["auc"] = round(float(roc_auc_score(y_test, best.predict_proba(X_test)[:, 1])), 4)
            except ValueError:
                pass
        return payload
    residual = np.asarray(y_test, dtype=float) - np.asarray(predicted, dtype=float)
    return {"kind": "regression",
            "points": [[round(float(p), 4), round(float(r), 4)] for p, r in zip(predicted, residual)][:240],
            "rmse": round(float(np.sqrt(np.mean(residual ** 2))), 4),
            "mae": round(float(mean_absolute_error(y_test, predicted)), 4)}


def _validation(best, task, X, y):
    """Cross-validated score for the winner: a second opinion on the single split."""
    from sklearn.model_selection import cross_val_score
    folds = 5 if len(y) <= 2500 else 3
    try:
        scores = cross_val_score(best, X, y, cv=folds, n_jobs=1,
                                 scoring="accuracy" if task == "classification" else "r2")
    except (ValueError, TypeError):
        return None
    return {"folds": folds, "metric": "Accuracy" if task == "classification" else "R²",
            "mean": round(float(scores.mean()), 4), "sd": round(float(scores.std()), 4)}


def predict_row(token, row):
    """Score one hand-entered row against the stored winner."""
    if not token or not isinstance(row, dict):
        raise ValueError("Run a model comparison before scoring rows.")
    with _MODEL_LOCK:
        entry = _MODEL_CACHE.get(token)
        if entry is not None:
            _MODEL_CACHE.move_to_end(token)
    if entry is None:
        raise ValueError("That comparison is no longer in memory. Run it again to score rows.")
    frame = pd.DataFrame([{f["name"]: row.get(f["name"]) for f in entry["features"]}])
    for f in entry["features"]:
        if f["kind"] == "number":
            frame[f["name"]] = pd.to_numeric(frame[f["name"]], errors="coerce")
        else:
            frame[f["name"]] = frame[f["name"]].map(lambda v: str(v) if pd.notna(v) else np.nan)
    prediction = entry["pipeline"].predict(frame)[0]
    if entry["task"] == "classification":
        label = str(entry["encoder"].inverse_transform([int(prediction)])[0])
        payload = {"prediction": label, "task": "classification"}
        if hasattr(entry["pipeline"], "predict_proba"):
            probabilities = entry["pipeline"].predict_proba(frame)[0]
            payload["probabilities"] = {str(c): round(float(p), 4)
                                        for c, p in zip(entry["encoder"].classes_, probabilities)}
        return payload
    return {"prediction": round(float(prediction), 4), "task": "regression"}


def model_bytes(token):
    """The fitted pipeline as a portable joblib file."""
    import joblib
    with _MODEL_LOCK:
        entry = _MODEL_CACHE.get(token)
    if entry is None:
        raise ValueError("That comparison is no longer in memory. Run it again to download the model.")
    buffer = io.BytesIO()
    joblib.dump(entry["pipeline"], buffer)
    return buffer.getvalue()


def compare_models(df, target, task="auto"):
    """Split before preprocessing, compare against a dummy baseline, explain on holdout."""
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

    if target not in df.columns:
        raise ValueError("Choose a target column from your dataset.")
    if task not in ("auto", "classification", "regression"):
        raise ValueError("Choose automatic, classification, or regression.")
    data = df.dropna(subset=[target]).head(10_000).copy()
    if len(data) < 30 or data[target].nunique() < 2:
        raise ValueError("Model comparison needs at least 30 labeled rows and two distinct target values.")
    y = data.pop(target)
    if task == "auto":
        task = "classification" if not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 10 else "regression"
    if task == "regression" and not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Regression requires a numeric target.")
    if task == "classification":
        y = y.astype(str)
        if y.nunique() > 30 or y.value_counts().min() < 2:
            raise ValueError("Classification needs 2–30 classes with at least two observations in each class.")
        # XGBoost's sklearn wrapper wants contiguous integer labels; encode once
        # here so every candidate sees the same target representation.
        encoder = LabelEncoder()
        y = pd.Series(encoder.fit_transform(y), index=y.index, name=y.name)
    else:
        encoder = None
    excluded = [c for c in data if data[c].isna().all() or data[c].nunique() <= 1 or
                (not pd.api.types.is_numeric_dtype(data[c]) and data[c].nunique() > 40)]
    excluded += [c for c in _identifier_columns(data) if c not in excluded]
    X = data.drop(columns=excluded)
    if X.shape[1] == 0:
        raise ValueError("No usable features remain. Add numeric or low-cardinality categorical columns.")
    nums = X.select_dtypes(include="number").columns.tolist()
    cats = [c for c in X.columns if c not in nums]
    for c in cats:
        X[c] = X[c].map(lambda v: str(v) if pd.notna(v) else np.nan)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=42,
        stratify=y if task == "classification" else None)
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), nums),
        ("category", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                               # Dense output: HistGradientBoosting rejects sparse input.
                               ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cats),
    ])
    candidates = [("Baseline", DummyClassifier(strategy="most_frequent") if task == "classification" else DummyRegressor())]
    candidates.extend(_candidate_models(task))
    results, pipelines = [], {}
    for name, estimator in candidates:
        from sklearn.base import clone
        pipeline = Pipeline([("prepare", clone(preprocessing)), ("model", estimator)])
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_test)
        score = accuracy_score(y_test, prediction) if task == "classification" else r2_score(y_test, prediction)
        secondary = f1_score(y_test, prediction, average="weighted", zero_division=0) if task == "classification" else mean_absolute_error(y_test, prediction)
        results.append({"name": name, "score": float(score), "secondary": float(secondary), "seconds": round(time.perf_counter() - start, 3)})
        pipelines[name] = pipeline
    results.sort(key=lambda v: v["score"], reverse=True)
    best = pipelines[results[0]["name"]]
    importance = permutation_importance(best, X_test, y_test, n_repeats=3, random_state=42,
                                       scoring="accuracy" if task == "classification" else "r2", max_samples=min(300, len(X_test)))
    features = sorted([{"name": c, "value": round(float(v), 4)} for c, v in zip(X.columns, importance.importances_mean)], key=lambda x: x["value"], reverse=True)
    spec = _feature_spec(X)
    diagnostics = _diagnostics(best, task, X_test, y_test, encoder)
    validation = _validation(best, task, X, y)
    token = _remember_model(best, encoder, task, spec)
    return clean_json({"task": task, "target": target, "metric": "Accuracy" if task == "classification" else "R²",
                       "secondaryMetric": "Weighted F1" if task == "classification" else "MAE",
                       "trainRows": len(X_train), "testRows": len(X_test), "excluded": excluded,
                       "results": results, "importance": features, "seed": 42,
                       "modelId": token, "features": spec, "diagnostics": diagnostics, "validation": validation,
                       "note": "Exploratory comparison on one fixed 75/25 split, not a production validation. Features may leak the target; review them before using a model. At most 10,000 labeled rows are used."})
