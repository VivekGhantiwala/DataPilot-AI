# Changelog

All notable changes to **DataPilot AI** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.2.1] - 2026-12-02

### Fixed
- **A fresh install could drift into a breaking major.** `requirements.txt` carried 19 open-ended lower bounds, so `plotly` could resolve to any future major. Every pin now has an upper bound at the next major, taken from the current release on PyPI. Raise a cap deliberately when you want a new major.
- **Test and lint tools were runtime dependencies.** `pytest`, `pytest-cov`, `flake8`, `black` and `isort` were listed in `requirements.txt`, and `setup.py` passes that file straight into `install_requires`, so every end user installed them. They now live only in the `dev` extra; CI already installed them explicitly.
- **The two manifests disagreed.** `pyproject.toml` was missing six runtime packages that `requirements.txt` declared: `catboost`, `lime`, `tqdm`, `joblib`, `pyarrow`, `openpyxl` and `python-dateutil`. `pip install .` and `pip install -r requirements.txt` produced different environments. Both now declare the same set.

### Added
- **The HTTP surface has tests.** `studio/server.py` carries the CORS check, the CSP and nosniff headers, the body-size limit and the endpoint allowlist, and had none while every other Studio module was covered. Ten cases run against a real server on an ephemeral loopback port.
- **A social preview card.** 1280×640, built from the Studio design tokens, with the HTML source committed so the wording can be re-rendered.

### Changed
- **The default Gemini model was retired.** `gemini-2.5-flash` was retired on 2026-12-01 and now forwards to `gemini-3.5-flash-lite`. The default is now `gemini-3.6-flash`, the current general-purpose flash release, and the Ask tab's setup card names it.

---

## [1.2.0] - 2026-12-02

### Added
- **Ask the data in words.** A new tab turns a plain question into a pandas snippet, runs it against the loaded frame in a separate process, and shows what came back: a table, a single number, a written answer, or a chart. The code it wrote is always on screen, and the reply is capped at 200 rows and 30 columns.
- **One automatic retry.** When the generated snippet crashes, the model is shown its own code and the traceback and asked again — once. A second failure is reported as a failure rather than retried forever, and an answer that came from the retry carries a "second attempt" pill so the recovery is never hidden.
- **Answers that announce themselves.** The reply feed is a polite live region, so a screen reader reads each new answer without moving focus, and a pending card with a spinner occupies the slot while the model is writing.
- **Copy the snippet.** The pandas code opens into a labelled bar with a Copy button; the clipboard falls back to a toast when the browser blocks it.
- **Two providers, one switch.** Gemini's `generateContent` and any OpenAI-compatible chat-completions endpoint both work. `DATAPILOT_LLM_PROVIDER` chooses one, `DATAPILOT_LLM_MODEL` and `DATAPILOT_LLM_BASE_URL` override the defaults, and the key stays in the environment Studio was started from — `/api/llm` reports whether a connection exists, never the key itself.
- **Model lab shortlist.** The comparison now scores seven algorithms against the naive baseline instead of three: logistic regression or ridge, random forest, extra trees, histogram gradient boosting, KNN, naive Bayes for classification (elastic net for regression), and XGBoost when it imports. One fixed 75/25 split, one seed, ranked by the task metric, with each fit timed.
- **Evidence, not just a ranking.** The winner now ships the confusion matrix it produced (with ROC AUC on binary targets) or its residuals with RMSE and MAE, a five-fold cross-validated score beside the single split, and its fitted pipeline kept in memory under a short token.
- **Score a row.** The winning pipeline answers hand-entered cases: one input per feature, medians as defaults, class probabilities when the model exposes them. The same token exports the fitted pipeline as a portable `.joblib` file.
- **A prediction tab.** The scoring form now has its own place in the sidebar instead of living under the ranking: the target, the winning algorithm and its held-out score sit above the form, and the tab explains itself when nothing has been trained yet. The model lab links straight to it once a comparison finishes.
- **Premium surface.** A refinement layer over the Studio tokens: four-step warm neutral ramp, warm three-level shadow scale, a real weight ladder (Segoe UI has no 550), balanced heading ragging, tabular figures for data, a sticky blurred topbar, a raised active nav card, a near-black primary action, tighter focus rings, and palette-tinted selection, scrollbars and placeholders.
- **Follow-ups remember the conversation.** Ask used to be stateless, so "and per group?" reached the model with nothing to stand on. The last three turns — the question, the code it produced and a one-line result summary — now travel with the new question, capped at 600 characters of code per turn so the prompt cannot grow without limit.
- **A stated reading of an ambiguous question.** The most common failure is not broken code, it is valid code answering a different question: nothing crashes, the number is simply wrong. When the question can be read more than one way the model now opens the snippet with `# assumes: <one line>`, and the answer card shows that line above the result.
- **Today's date, in the prompt.** "Last month" had no anchor, so the model guessed. Every prompt now opens with the real date and the instruction to turn relative ranges into absolute ones before filtering.
- **A gate in front of the snippet.** Before anything runs, the generated code is parsed and walked: imports, private attributes, scope changes and a list of dangerous names are refused, and the refusal is fed back into the single repair attempt as a sentence the model can act on. Blocking substrings would not work — `getattr(__builtins__, "ev" + "al")` walks straight through it.
- **Edit and run.** The snippet is no longer read-only: Edit & run opens it in a textarea, runs the edited version in the same sandbox without calling the model, and marks the answer "edited" so it is never mistaken for a model answer. The gate applies to edits too.
- **Follow-up chips.** Every answer ends with up to three questions derived from what it returned — chart this by that, per-group, over time, distribution — instead of one fixed list.

### Fixed
- **Gradient boosting silently reproduced the baseline.** Histogram gradient boosting defaults to 20 samples per leaf, so any frame with fewer than 40 training rows could not split at all and predicted the constant prior — it looked like a model that had failed to learn. Leaves now allow five rows, one-hot encoding produces dense output (the estimator rejects sparse), and a regression test pins boosting above the baseline.
- **Empty confusion-matrix cells read as successes.** Every diagonal cell was painted as a hit, including zeros, so a model that predicted one class everywhere looked perfect on a three-class target. Hits now require a count.
- **The prediction form was unstyled.** Number fields fell back to the browser's
  default control — grey `inset` border, square corners, 17px text, spin buttons —
  sitting directly beside themed dropdowns. They now share one control style:
  40px tall, hairline border, 6px radius, tabular figures, no spinners, the same
  focus ring; 46px and 16px text below 760px so touch and iOS are not second class.
- **Row identifiers were trained on.** A column of unique sequential integers — or a name like `id`, `index`, `customer_id` — carries no signal, but trees split on it and nearest-neighbour models measure distance in row numbers; the scoring form also asked the user to type an ID. Such columns are now excluded from features and listed with the other unusable columns.
- **The Ask tab offered only two suggestions.** Its prompts were drawn from columns typed `category`, but the profiler labels most string columns `text`, so the group-by questions silently disappeared. Both types now count, and text columns never come from date fields.
- **The Ask input and its button disagreed by a pixel.** At narrow widths the field grew to 45px against the button's 44px. One padding step puts both at 44px from desktop to phone.
- **Every snippet failed on Windows.** The child process runs with a stripped environment and no `HOME`, so matplotlib's fallback to `Path.home()` raised `RuntimeError: Could not determine home directory` before any snippet ran. `MPLCONFIGDIR` now points into the request's throwaway folder rather than widening the environment, which would leak the server's secrets.

### Security
- **File verbs are refused in model-written snippets.** `open` was withheld, but pandas hands the snippet `pd`, so `pd.read_pickle(path)` was remote code execution and `df.to_csv(path)` wrote anywhere the server could. Every `read_*` and `to_*` attribute is now blocked behind a fail-closed prefix rule with an allowlist for in-memory conversions, plus the save and load verbs on numpy and matplotlib. An unknown file verb added in a future pandas release is blocked by default.
- **The snippet process no longer inherits the server's environment.** It receives only `PATH`, `SYSTEMROOT`, `TEMP` and `TMP`.

### Documentation
- **The docs were rewritten in plain prose.** The README dropped its animated badges, emoji headers and progress bars while keeping every factual claim; the roadmap dates that were guesses are gone. CONTRIBUTING, the changelog headers, the issue and PR templates, and PRODUCT.md were cleaned up the same way.
- **Three factual errors corrected.** The documented line length was 100 but the tooling sets 120; the clone URL in CONTRIBUTING named the wrong repository; and the 1.0.0 changelog table carried the wrong year.
- **Emoji decoration was stripped from user-facing output** across `src/` and `cli.py`, along with inflated wording in docstrings.
- **Eight screenshots of the running Studio** are embedded in the README under a Screens section.
- **The package version was stale at 1.0.0** in both `pyproject.toml` and `setup.py` while 1.1.0 had already been tagged, so a fresh install reported the wrong version. Both now read 1.2.0.

### Coming Soon
- Deep Learning integration with TensorFlow/PyTorch
- Natural Language Query interface
- Cloud deployment templates (AWS, GCP, Azure)
- Real-time streaming data analysis
- Advanced feature store integration

---

## [1.1.0] - 2026-11-30

### DataPilot Studio is now the primary interface

The repository shipped two interfaces and never said which one to use. Studio wins: it does the same work on one local process, with no build step and no dependency on a Streamlit runtime.

### Added
- **DataPilot Studio** — a local-first workspace on `127.0.0.1` with six sections (Overview, Data explorer, Discoveries, Preprocess, Model lab, Reports), served by a stdlib HTTP server with a strict CSP.
- `ExploratoryAnalysis.full_analysis()` — runs the standard sweep in one call, capturing a per-section error instead of aborting the whole report when one section does not apply.
- `DataPreprocessor.load_dataframe()` — in-memory entry point that records the same baseline as `load_data()`.
- `DataPreprocessor.get_preprocessing_summary()` — a measured before → after account: shape, rows/columns removed, missing cells before and after, and the transformers that were actually fitted.
- Pipeline and notebook export from Preprocess and Model lab: plain pandas + scikit-learn, no DataPilot import in the output.

### Changed
- README documents Studio as the primary interface; the Streamlit dashboard is labelled legacy v1.
- Studio route changes now set `document.title` and move focus to the new page heading, so hash navigation is usable with a keyboard or a screen reader.
- `Escape` closes the mobile drawer and returns focus to the menu button.
- A cleaning pass whose options change nothing now says so, instead of rendering a before → after table of identical figures.
- Null cells use a documented `.null-cell` token instead of an inline low-contrast grey.
- Reports no longer overflow the viewport below 760px: the sheet stacks, the table scrolls inside its own box, and provenance labels shrink.
- Scrollbars are thin and themed on every scroll region instead of the default Windows chrome, and the page reserves its gutter so routes do not shift sideways.
- Dropdowns use a drawn chevron with explicit hover, focus, disabled and option states instead of the native Windows arrow.
- **Native dropdown menus are replaced by a themed listbox.** A `<select>` popup is drawn by the operating system, so it ignored every token in the design no matter how the closed control was styled. `studio/static/select.js` keeps the real `<select>` in the DOM — its value, `change` event and any listener keep working — but hides it behind a combobox button and renders its own popup: page-coloured surface, shadow, check glyph on the current option, accent row for the keyboard cursor, type-ahead, and `Enter`/`Space`/arrows/`Home`/`End`/`Escape` handling with focus kept on the button. Options are rebuilt on every open, so re-rendered lists stay correct. The pointer and the keyboard share one cursor, so hovering a row highlights it exactly as the arrows would; disabled rows are skipped by arrows, `Home`/`End` and type-ahead; picking the option already selected no longer fires a redundant `change`; typing a letter while the control is closed jumps to the first match without opening, as a native select does; the field caption opens the menu; the popup repositions on resize instead of closing and clamps to the viewport on narrow screens; and a page re-render sweeps the popups it orphaned.
- The explorer search box and the command palette field now show a focus ring; focus was previously invisible when tabbing into them.

### Fixed
- `AdaBoostClassifier(algorithm="SAMME")` removed — dropped in scikit-learn 1.6.
- `XGBClassifier(use_label_encoder=...)` removed — dropped in XGBoost 2.1.
- Preprocessing no longer raises `Columns must be same length as key` when a numeric column is entirely missing; empty columns are dropped before imputation.
- Dependency upper bounds added to `requirements.txt` and `pyproject.toml`, so a fresh install cannot silently drift into a broken major version.
- Test suite reconciled with the real API surface — **48 passed, 0 failed**.

---

## [1.0.0] - 2025-12-02

### Initial Release

This is the first official release of **DataPilot AI** - Your Intelligent Data Analysis Copilot!

### Added

#### Exploratory Data Analysis (EDA)
- Automated statistical summaries (mean, median, mode, variance, skewness, kurtosis)
- Distribution analysis with histograms, box plots, and density plots
- Correlation analysis with interactive heatmaps
- Target variable analysis and class balance detection
- Data quality reports (missing values, duplicates, outliers)
- Automated data profiling

#### Data Preprocessing
- Intelligent missing value handling (mean, median, mode, KNN, iterative imputation)
- Outlier detection and treatment (IQR, Z-score, Isolation Forest, LOF)
- Feature encoding (one-hot, label, target, ordinal encoding)
- Feature scaling (Standard, MinMax, Robust, MaxAbs scalers)
- Class balancing with SMOTE and random sampling

#### AutoML Pipeline
- Automated model selection for classification and regression
- Hyperparameter tuning with cross-validation
- Support for multiple algorithms:
  - Random Forest
  - XGBoost
  - LightGBM
  - CatBoost
  - SVM
  - Logistic/Linear Regression
  - Gradient Boosting
- Model leaderboard and comparison
- Best model export and persistence

#### Time Series Analysis
- Time series decomposition (trend, seasonality, residuals)
- Multiple forecasting methods (ARIMA, SARIMA, Prophet, Exponential Smoothing)
- Anomaly detection in time series data
- Interactive forecast visualization with confidence intervals
- Seasonality and trend analysis

#### Model Explainability
- SHAP (SHapley Additive exPlanations) integration
- LIME (Local Interpretable Model-agnostic Explanations)
- Feature importance plots (built-in and permutation)
- Partial dependence plots (PDP)
- Individual prediction explanations

#### AI Insights
- Automated data quality issue detection
- Smart recommendations for preprocessing
- Feature engineering suggestions
- Pattern and anomaly detection
- Automated report generation

#### Interactive Dashboard
- Streamlit-based web interface
- File upload support (CSV, Excel, JSON)
- Interactive visualizations with Plotly
- Real-time analysis and model training
- Export results and reports

#### Command Line Interface
- `analyze` - Run exploratory data analysis
- `automl` - Train models with AutoML
- `timeseries` - Time series forecasting
- `preprocess` - Data preprocessing
- `dashboard` - Launch web interface

#### DevOps & Deployment
- Docker support with optimized Dockerfile
- GitHub Actions CI/CD pipeline
- Comprehensive test suite with pytest
- Code quality checks (flake8, black, isort)

#### Documentation
- Detailed README with examples
- API documentation
- Contributing guidelines
- Code of Conduct
- Security policy

---

## Version History

| Version | Date | Description |
|:-------:|:----:|:------------|
| 1.0.0 | 2025-12-02 | Initial release |

---

## Links

- **Repository**: [https://github.com/VivekGhantiwala/DataPilot-AI](https://github.com/VivekGhantiwala/DataPilot-AI)
- **Issues**: [https://github.com/VivekGhantiwala/DataPilot-AI/issues](https://github.com/VivekGhantiwala/DataPilot-AI/issues)
- **Discussions**: [https://github.com/VivekGhantiwala/DataPilot-AI/discussions](https://github.com/VivekGhantiwala/DataPilot-AI/discussions)

---

By [Vivek Ghantiwala](https://github.com/VivekGhantiwala)
