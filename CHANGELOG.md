# 📋 Changelog

All notable changes to **DataPilot AI** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### 🚧 Coming Soon
- Deep Learning integration with TensorFlow/PyTorch
- Natural Language Query interface
- Cloud deployment templates (AWS, GCP, Azure)
- Real-time streaming data analysis
- Advanced feature store integration

---

## [1.1.0] - 2026-11-30

### 🖥️ DataPilot Studio is now the primary interface

The repository shipped two interfaces and never said which one to use. Studio wins: it does the same work on one local process, with no build step and no dependency on a Streamlit runtime.

### ✨ Added
- **DataPilot Studio** — a local-first workspace on `127.0.0.1` with six sections (Overview, Data explorer, Discoveries, Preprocess, Model lab, Reports), served by a stdlib HTTP server with a strict CSP.
- `ExploratoryAnalysis.full_analysis()` — runs the standard sweep in one call, capturing a per-section error instead of aborting the whole report when one section does not apply.
- `DataPreprocessor.load_dataframe()` — in-memory entry point that records the same baseline as `load_data()`.
- `DataPreprocessor.get_preprocessing_summary()` — a measured before → after account: shape, rows/columns removed, missing cells before and after, and the transformers that were actually fitted.
- Pipeline and notebook export from Preprocess and Model lab: plain pandas + scikit-learn, no DataPilot import in the output.

### 🔧 Changed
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

### 🐛 Fixed
- `AdaBoostClassifier(algorithm="SAMME")` removed — dropped in scikit-learn 1.6.
- `XGBClassifier(use_label_encoder=...)` removed — dropped in XGBoost 2.1.
- Preprocessing no longer raises `Columns must be same length as key` when a numeric column is entirely missing; empty columns are dropped before imputation.
- Dependency upper bounds added to `requirements.txt` and `pyproject.toml`, so a fresh install cannot silently drift into a broken major version.
- Test suite reconciled with the real API surface — **48 passed, 0 failed**.

---

## [1.0.0] - 2025-12-02

### 🎉 Initial Release

This is the first official release of **DataPilot AI** - Your Intelligent Data Analysis Copilot!

### ✨ Added

#### 🔍 Exploratory Data Analysis (EDA)
- Automated statistical summaries (mean, median, mode, variance, skewness, kurtosis)
- Distribution analysis with histograms, box plots, and density plots
- Correlation analysis with interactive heatmaps
- Target variable analysis and class balance detection
- Data quality reports (missing values, duplicates, outliers)
- Automated data profiling

#### 🧹 Data Preprocessing
- Intelligent missing value handling (mean, median, mode, KNN, iterative imputation)
- Outlier detection and treatment (IQR, Z-score, Isolation Forest, LOF)
- Feature encoding (one-hot, label, target, ordinal encoding)
- Feature scaling (Standard, MinMax, Robust, MaxAbs scalers)
- Class balancing with SMOTE and random sampling

#### 🤖 AutoML Pipeline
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

#### 📈 Time Series Analysis
- Time series decomposition (trend, seasonality, residuals)
- Multiple forecasting methods (ARIMA, SARIMA, Prophet, Exponential Smoothing)
- Anomaly detection in time series data
- Interactive forecast visualization with confidence intervals
- Seasonality and trend analysis

#### 🔮 Model Explainability
- SHAP (SHapley Additive exPlanations) integration
- LIME (Local Interpretable Model-agnostic Explanations)
- Feature importance plots (built-in and permutation)
- Partial dependence plots (PDP)
- Individual prediction explanations

#### 🧠 AI Insights
- Automated data quality issue detection
- Smart recommendations for preprocessing
- Feature engineering suggestions
- Pattern and anomaly detection
- Automated report generation

#### 🎨 Interactive Dashboard
- Streamlit-based web interface
- File upload support (CSV, Excel, JSON)
- Interactive visualizations with Plotly
- Real-time analysis and model training
- Export results and reports

#### ⌨️ Command Line Interface
- `analyze` - Run exploratory data analysis
- `automl` - Train models with AutoML
- `timeseries` - Time series forecasting
- `preprocess` - Data preprocessing
- `dashboard` - Launch web interface

#### 🐳 DevOps & Deployment
- Docker support with optimized Dockerfile
- GitHub Actions CI/CD pipeline
- Comprehensive test suite with pytest
- Code quality checks (flake8, black, isort)

#### 📚 Documentation
- Detailed README with examples
- API documentation
- Contributing guidelines
- Code of Conduct
- Security policy

---

## Version History

| Version | Date | Description |
|:-------:|:----:|:------------|
| 1.0.0 | 2024-12-02 | 🎉 Initial Release |

---

## 🔗 Links

- **Repository**: [https://github.com/VivekGhantiwala/DataPilot-AI](https://github.com/VivekGhantiwala/DataPilot-AI)
- **Issues**: [https://github.com/VivekGhantiwala/DataPilot-AI/issues](https://github.com/VivekGhantiwala/DataPilot-AI/issues)
- **Discussions**: [https://github.com/VivekGhantiwala/DataPilot-AI/discussions](https://github.com/VivekGhantiwala/DataPilot-AI/discussions)

---

<div align="center">

Made with ❤️ by [Vivek Ghantiwala](https://github.com/VivekGhantiwala)

</div>
