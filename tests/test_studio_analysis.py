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
