"""The Studio model comparison must compare a real shortlist, not three names."""

import numpy as np
import pandas as pd
import pytest

from studio.analysis import compare_models


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(7)
    rows = 240
    df = pd.DataFrame({
        "x1": rng.normal(size=rows),
        "x2": rng.normal(size=rows),
        "kind": rng.choice(["a", "b", "c"], size=rows),
    })
    df["y"] = ((df["x1"] > 0) | (df["kind"] == "a")).astype(int)
    return df


def test_shortlist_covers_the_standard_families(frame):
    result = compare_models(frame, "y")
    names = [row["name"] for row in result["results"]]
    assert {"Baseline", "Logistic regression", "Random forest", "Extra trees",
            "Gradient boosting", "KNN"} <= set(names)
    assert len(names) >= 6
    assert all(np.isfinite(row["score"]) for row in result["results"])
    assert all(0.0 <= row["score"] <= 1.0 for row in result["results"])


def test_boosted_trees_beat_the_baseline_on_signal(frame):
    """Guards the min_samples_leaf regression: a 240-row frame cannot split
    under the library default of 20 leaves-per-side, which silently reproduced
    the dummy baseline and made the winner look like noise."""
    result = compare_models(frame, "y")
    by_name = {row["name"]: row["score"] for row in result["results"]}
    assert by_name["Gradient boosting"] > by_name["Baseline"]
    assert by_name["Random forest"] > by_name["Baseline"]


@pytest.fixture(scope="module")
def result(frame):
    return compare_models(frame, "y")


def test_comparison_ships_evidence_and_a_scoring_handle(result):
    """The lab must return what it saw, not just a ranking: a matrix that adds
    up to the held-out rows, a cross-validated second opinion, and a token
    that lets the UI score rows without refitting."""
    assert result["modelId"]
    assert {f["name"] for f in result["features"]} <= {"x1", "x2", "kind"}
    diagnostics = result["diagnostics"]
    assert diagnostics["kind"] == "classification"
    assert len(diagnostics["matrix"]) == len(diagnostics["labels"]) == 2
    assert sum(map(sum, diagnostics["matrix"])) == result["testRows"]
    assert diagnostics["auc"] is not None
    assert 0.0 <= diagnostics["auc"] <= 1.0
    assert result["validation"]["folds"] in (3, 5)
    assert 0.0 <= result["validation"]["mean"] <= 1.0


def test_predict_row_scores_and_reports_probabilities(result):
    from studio.analysis import predict_row
    scored = predict_row(result["modelId"], {"x1": 2.0, "x2": 0.0, "kind": "a"})
    assert scored["prediction"] in {"0", "1"}
    assert abs(sum(scored["probabilities"].values()) - 1.0) < 0.01


def test_unknown_model_id_is_rejected():
    from studio.analysis import predict_row
    with pytest.raises(ValueError):
        predict_row("missing", {"x1": 1.0})


def test_row_identifiers_are_not_features(frame):
    """A row counter is not a predictor: left in, nearest-neighbour models read
    it as distance and the scoring form asks the user for an ID."""
    import numpy as np
    frame = frame.copy()
    frame.insert(0, "id", np.arange(1, len(frame) + 1))
    result = compare_models(frame, "y")
    assert "id" in result["excluded"]
    assert all(row["name"] != "id" for row in result["features"])
    assert "id" not in {row["name"] for row in result["importance"]}


def test_model_exports_as_joblib(result):
    from studio.analysis import model_bytes
    blob = model_bytes(result["modelId"])
    assert blob[:2] == b"\x80\x04"  # pickle protocol 4 header written by joblib
    assert len(blob) > 500
