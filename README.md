# DataPilot AI

An open-source toolkit for exploratory data analysis, automated machine learning, and model explainability. It ships a local web workspace (**DataPilot Studio**), a command-line interface, and a Python library.

The project aims to cover the whole path from a raw dataset to an explained model: profile the file, clean it, compare algorithms against a baseline, explain what drove the result, and export the code that produced it.

> **Status:** beta. The core modules work and are tested, but the interfaces are still moving and there is no stability guarantee across minor versions yet.

## What is in the box

- **DataPilot Studio** — a local web workspace, the primary interface. Upload a CSV, explore it, clean it, compare models, and export the pipeline as Python. Runs on `127.0.0.1` only.
- **Exploratory data analysis** — column types, missing values, duplicates, distributions, correlations, and outlier summaries.
- **AutoML** — trains and compares several algorithms with cross-validation, and reports them against a naive baseline.
- **Time series** — decomposition and forecasting with statsmodels.
- **Explainability** — SHAP and LIME explanations for any scikit-learn compatible model.
- **Preprocessing** — a configurable pipeline for missing values, duplicates, outliers, scaling, and encoding.
- **CLI and Python API** — the same capabilities, scriptable.

## Requirements

- Python 3.9 or newer (3.11 recommended)
- pip
- Git

## Installation

Clone the repository and install it into a virtual environment:

```bash
git clone https://github.com/VivekGhantiwala/DataPilot-AI.git
cd DataPilot-AI

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -e .
```

If you only need the dependencies:

```bash
pip install -r requirements.txt
```

With optional extras:

```bash
pip install -e ".[dev]"     # test and lint tooling
pip install -e ".[docs]"    # Sphinx
pip install -e ".[all]"     # both
```

With Docker:

```bash
docker build -t datapilot-ai .
docker run -p 8501:8501 datapilot-ai
```

## Quick start

```bash
python cli.py --help          # see the available commands
pytest tests/ -v              # run the test suite
python cli.py studio          # launch the Studio workspace
```

## DataPilot Studio

Studio is a single local process that serves a small web workspace. There is no account, no cloud upload, no API key, and nothing beyond the project's Python dependencies to install.

```bash
python cli.py studio
# or
python -m studio --port 8765
```

Then open `http://127.0.0.1:8765`. The server binds to loopback only.

### Screens

All screenshots below are the running application against the bundled sample dataset, captured at 1440×900. Nothing is mocked up.

**Overview** — the strongest finding, data quality, headline figures, and the pipeline rail.

![DataPilot Studio overview](docs/screenshots/01-overview.png)

**Data explorer** — per-column types, distinct values, and missing counts.

![Data explorer](docs/screenshots/02-data-explorer.png)

**Discoveries** — observations computed from statistical rules, not a language model.

![Discoveries](docs/screenshots/03-discoveries.png)

**Preprocess** — a cleaning pass with a before → after accounting of every row and cell.

![Preprocess](docs/screenshots/04-preprocess.png)

**Model lab** — seven algorithms scored against a naive baseline on one held-out split. Here XGBoost reaches R² 0.938 against a 0.000 baseline.

![Model lab](docs/screenshots/05-model-lab.png)

**Prediction** — score a single row against the winning pipeline.

![Prediction](docs/screenshots/06-prediction.png)

**Reports** — a printable reading of the dataset, plus the pipeline as code.

![Reports](docs/screenshots/07-reports.png)

**Ask** — plain-English questions answered by a model-written pandas snippet. This screen shows the unconfigured state, since no model key was set in the environment that produced it.

![Ask](docs/screenshots/08-ask.png)

| Section | What it shows |
| --- | --- |
| Overview | A one-scroll reading: the strongest finding, dataset shape, completeness, the primary measure over time, and segment share. |
| Data explorer | Per-column types and coverage, a Pearson correlation matrix, and a searchable, filterable row preview. |
| Discoveries | Missing cells, duplicates, period-over-period change, segment share, and the strongest relationship — from deterministic rules, not a language model. |
| Preprocess | Deduplicate, handle missing values (flag, drop, or fill), and tame outliers with a before → after accounting of every row and cell. Export the cleaned copy as CSV, or the pass itself as a runnable `.py` script or `.ipynb` notebook. |
| Model lab | Three candidates judged against a naive baseline on a fixed 75/25 split, with permutation importance, exportable as a complete pipeline. |
| Ask | Ask a question in plain English. An external model writes a short pandas snippet, which runs in a sandboxed child process and returns a number, a table, a sentence, or a chart. Requires `GEMINI_API_KEY` or an OpenAI-compatible endpoint. |

### Design choices

- **It runs on loopback only.** Uploaded data is held in memory for the duration of a request. There is no server to deploy and no telemetry.
- **It does not oversell a result.** Every model is compared against a naive `DummyClassifier` / `DummyRegressor` baseline on held-out rows, and the interface says plainly when nothing beats the baseline.
- **Model results are exploratory.** They come from one fixed split on at most 10,000 rows, which is not a production validation, and the interface says so next to the numbers.
- **The exported code is the code that ran.** Preprocess and Model lab export plain pandas and scikit-learn with no DataPilot import. The header records the measured before → after accounting, so the export checks itself.
- **Nothing is described that did not happen.** The report carries a model check only when a comparison was run.
- **There is no build step.** The interface is plain HTML, CSS, and vanilla JavaScript served by Python's standard library.

## Streamlit dashboard (legacy)

The original dashboard is still in the repository and still runs:

```bash
streamlit run dashboard/app.py
```

Then open `http://localhost:8501`. It overlaps with what Studio now covers, so treat it as a v1 artifact. Studio is the maintained interface, and fixes land there first.

## Command line

```bash
# Exploratory data analysis
python cli.py analyze -i data.csv -t target_column -o report.txt

# AutoML training
python cli.py automl -i data.csv -t target --task classification --max-models 10

# Time series forecasting
python cli.py timeseries -i sales.csv --date-column date --value-column sales -f 30

# Preprocessing
python cli.py preprocess -i raw.csv -o clean.csv --scale --encode

# Report
python cli.py report -i data.csv -o report.html --title "Analysis Report"
```

## Python API

### AutoML

```python
from src import AutoML
import pandas as pd

data = pd.read_csv("your_data.csv")
X = data.drop(columns=["target"])
y = data["target"]

automl = AutoML(
    task="classification",   # or "regression", "auto"
    max_models=10,
    cv_folds=5,
)
automl.fit(X, y)

print(automl.get_leaderboard())
print(automl.summary())

predictions = automl.predict(X_new)
automl.save("best_model.pkl")
```

The leaderboard below shows the shape of the output, not a measured benchmark. No run of this repository produced these numbers; real values depend entirely on your data.

```
Rank | Model         | Accuracy | F1     | ROC-AUC | Time (s)
-----+---------------+----------+--------+---------+---------
1    | XGBoost       | 0.9421   | 0.9385 | 0.9712  | 2.3
2    | LightGBM      | 0.9398   | 0.9362 | 0.9689  | 1.1
3    | Random Forest | 0.9356   | 0.9318 | 0.9645  | 4.7
```

### Exploratory data analysis

```python
from src import ExploratoryAnalysis
import pandas as pd

data = pd.read_csv("your_data.csv")

eda = ExploratoryAnalysis(data)
eda.print_report()

correlations = eda.correlation_analysis()
missing = eda.missing_value_analysis()
outliers = eda.detect_outliers_summary()
stats = eda.get_statistics()
```

### Time series

```python
from src import TimeSeriesAnalyzer
import pandas as pd

data = pd.read_csv("sales_data.csv")

ts = TimeSeriesAnalyzer(data=data, date_column="date", value_column="sales")
ts.analyze()

forecast = ts.forecast(periods=30, method="auto")
ts.plot_forecast(forecast)
print(ts.generate_report())
```

### Explainability

```python
from src import ModelExplainer
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X_train, y_train)

explainer = ModelExplainer(
    model=model,
    X_train=X_train,
    feature_names=X_train.columns.tolist(),
    task="classification",
)

explanation = explainer.explain_prediction(X_test.iloc[0])
explainer.plot_shap_summary(X_test)
importance = explainer.get_feature_importance()
report = explainer.generate_report(X_test)
```

### Preprocessing

```python
from src import DataPreprocessor

prep = DataPreprocessor()
prep.load_data("raw_data.csv")

# Whole pipeline in one call
clean_data = prep.preprocess_pipeline(
    handle_missing=True,
    remove_dups=True,
    handle_outliers_flag=True,
    scale=True,
    encode=True,
)

# Or step by step
prep.handle_missing_values(strategy="auto")
prep.remove_duplicates()
prep.handle_outliers(method="clip")       # or "iqr", "zscore"
prep.scale_features(method="standard")    # or "minmax", "robust"
prep.encode_categorical(method="onehot")  # or "label"
```

## Project layout

```
src/            Core library
  ai_insights.py      Pattern summaries over a dataset
  automl.py           Model training and comparison
  data_preprocessing.py
  eda.py
  explainability.py   SHAP and LIME
  ml_models.py
  time_series.py
  visualization.py
  report_generator.py
  data_generator.py

studio/         Local web workspace (primary interface)
  server.py           Loopback-only stdlib server with a strict CSP
  analysis.py         Profiling and held-out model comparison
  ask.py, llm.py, codegen.py, _ask_worker.py   The Ask feature
  static/             Plain HTML, CSS, and JavaScript

dashboard/      Streamlit dashboard (legacy v1)
tests/          pytest suite
data/           Sample dataset
cli.py          Command-line entry point
```

## Roadmap

Completed:

- Core EDA, AutoML, preprocessing, time series, and explainability modules
- DataPilot Studio
- CLI and Docker support

Planned:

- Deeper integration with the deep-learning stack
- A natural-language query interface beyond the current Ask tab
- Cloud deployment templates
- Streaming analysis and MLOps hooks

The dates and percentages in earlier versions of this file were planning guesses, not measurements, so they have been removed.

## FAQ

**How is this different from other AutoML tools?**
It combines profiling, AutoML, time series, and explainability in one toolkit, and exports the code that produced the result.

**Which Python versions are supported?**
3.9 through 3.12. 3.11 is recommended.

**Can I explain my own models?**
Yes. `ModelExplainer` works with any scikit-learn compatible model.

**Can I deploy the dashboard?**
The Streamlit dashboard can be deployed to Streamlit Cloud, Heroku, or any Docker host. Studio is designed for local use on loopback and is not meant to be exposed publicly as-is.

**What data formats are supported?**
CSV, Excel, Parquet, JSON, and pandas DataFrames.

**How fast is AutoML?**
It depends on data size and model count. LightGBM and XGBoost are the fastest of the set. Any timing figures you see elsewhere are rough guidance, not measured benchmarks.

**Can I customize preprocessing?**
Yes. Use `preprocess_pipeline()` for the whole thing, or chain the individual methods.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports and feature requests go through GitHub issues. This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Security

See [SECURITY.md](SECURITY.md) for how to report a vulnerability.

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgments

Built on pandas, NumPy, scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, LIME, statsmodels, Plotly, and Streamlit.
