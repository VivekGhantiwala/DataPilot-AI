# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Primary user: a data analyst or data scientist working alone on a dataset they already have. They open DataPilot with a CSV in hand, before writing any pipeline code, to find out what is actually in the file — shape, column types, missing values, duplicates, distributions, correlations, segment mix — and to get a first read on whether a target is predictable. They are comfortable with Python but do not want to hand-write exploratory boilerplate for the tenth time.

Other audiences the README claims (non-technical business analysts, developers embedding the library, learners) were not confirmed in the interview and are not approved drivers of product decisions. Treat them as unproven secondary audiences, not co-equal users.

## Product Purpose

DataPilot turns a raw CSV into a legible picture of what is inside it and a first honest read on whether it can be modeled, without setup, accounts, or cloud services. Success means the user reaches a trustworthy understanding of their dataset faster than by writing the equivalent pandas by hand, and can act on it — go deeper, run a model sanity check, export findings.

Two interfaces ship in this repository:

- **DataPilot Studio** (`studio/`) — the canonical surface going forward, confirmed by the author.
- **The Streamlit dashboard** (`dashboard/app.py`) — the v1 surface, kept in the repository as legacy. It stays untouched; no further investment is planned against it.

## Positioning

**Local-first privacy.** The entire analysis runs on the user's own machine, in memory, with no account, no cloud upload, and no API key. This is the one claim the code proves end to end and the one the author chose as the product's core claim.

Evidence in code:

- The Studio server binds `127.0.0.1` only (`studio/server.py`, `main()`).
- Every response carries a strict `Content-Security-Policy` (`default-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'`) plus `X-Content-Type-Options: nosniff` and `Cache-Control: no-store`.
- Cross-origin `POST`s are rejected by an `Origin` check; a missing `Origin` and a same-host `Origin` are the only accepted cases.
- The analysis path (`studio/analysis.py`) makes no outbound network calls; the demo dataset is generated in-process with a fixed seed rather than fetched.

Deliberately recorded caveat: local execution is **not unique** in this category — `ydata-profiling` and a local Jupyter session are local too. The claim earns its weight only alongside the honest-modeling and transparency stances below, which are the supporting differentiators rather than the headline.

## Operating Context

- Single-developer, open-source project under the MIT license, public at `github.com/VivekGhantiwala/DataPilot-AI`.
- Built for the author's own real analysis work **and** as a public portfolio piece. Both goals are confirmed; they are not in tension on the current evidence, but any decision that trades one for the other should be raised explicitly rather than assumed.
- Studio launches locally with `python -m studio`, defaulting to `http://127.0.0.1:8765` (port configurable via `--port`).
- The Streamlit dashboard launches with `python cli.py dashboard` or `streamlit run dashboard/app.py`.
- Data sources: `data/sample_data.csv` for the Streamlit path; Studio generates a deterministic synthetic retail demo in-process (`demo_data()` in `studio/analysis.py`, seed 42, 2,400 orders, 36 injected missing values).
- `design-plans/` holds three agent-written implementation plans targeting `dashboard/app.py` at commit `c8fcc0c`. They predate the Studio decision, are unreviewed, and cover the now-legacy surface. They are not approved roadmap; treat them as historical evidence of the Streamlit design system, not as work to resume.

## Capabilities and Constraints

Confirmed:

- **Library.** `src/` exports ten classes: `DataPreprocessor`, `ExploratoryAnalysis`, `DataVisualizer`, `MLModels`, `AutoML`, `TimeSeriesAnalyzer`, `ModelExplainer`, `AIInsights`, `DataGenerator`, `ReportGenerator` (`src/__init__.py`). Packaged as `datapilot-ai` v1.0.0, Python >= 3.9, setuptools.
- **CLI.** `cli.py` provides `analyze`, `automl`, `timeseries`, `preprocess`, `report`, and `dashboard` commands.
- **Studio analysis.** UTF-8 CSV import (≤ 8 MB body cap, ≤ 50,000 rows, ≤ 80 columns), dataset profiling (column types, missing counts, duplicates, completeness, uniqueness), selectable group/metric/segment, monthly time series or histogram series, segment breakdown, correlation matrix, preview sample, and rule-based insights.
- **Studio modeling.** Model comparison judged against a dummy baseline on a held-out split, with permutation importance for explanation. Runs are serialized by a single lock (HTTP 429 if one is already running).
- **Studio request guards.** JSON-only (`415`), body size bounded (`413`), `Origin` checked (`403`), unexpected failures logged server-side and returned as a generic message (`500`) so internals are not leaked.
- **Tests.** `tests/test_automl.py`, `tests/test_eda.py`, `tests/test_preprocessing.py` (pytest) covering the library modules.

Undecided or incomplete — recorded as gaps, not decisions:

- **Studio is invisible to the rest of the repository.** Nothing outside `studio/` references it: no README section, no `cli.py` command, no `pyproject.toml` packaging or entry point, no CHANGELOG entry. Given Studio is the canonical surface, this is a known gap with no decision attached yet.
- **Streamlit is still a declared core dependency** (`pyproject.toml`, `requirements.txt`) even though its dashboard is now legacy. Whether it stays a required install is undecided.
- **Version identity is inconsistent.** The package is `1.0.0`, Studio's interface reports `v2.0`, and the CHANGELOG's newest entry is `1.0.0` dated 2024-12-02. No version decision has been made for Studio.
- **The README roadmap is aspirational, not committed.** Its v1.1.0 and v2.0.0 items (deep learning integration, natural-language query interface, cloud deployment templates, real-time streaming, feature store integration, MLOps pipeline, model monitoring, A/B testing framework) carry no confirmed timeline. **Cloud deployment templates directly contradict the local-first positioning** and must not be built without an explicit decision that reverses the core claim.
- **Overlap between the two surfaces is unresolved.** Studio's profiling and model comparison overlap the Streamlit dashboard's tabs. No decision has been made about reconciling, deduplicating, or retiring either set.

## Brand Commitments

- **Name:** DataPilot / DataPilot Studio. **Author:** Vivek Ghantiwala. **License:** MIT. **Repository:** `github.com/VivekGhantiwala/DataPilot-AI`.
- **Voice stance, observed in shipped copy and treated as binding until the author changes it:** plain-spoken and non-overclaiming about what an analysis can support. The product states that discoveries come from transparent statistical rules rather than a language model, and that model results are exploratory. Correlation is described as association, not causation.
- **Studio's own self-description**, shipped in-product and to be preserved: a "free, open-source data workspace ... built with Python, pandas, scikit-learn, and a lightweight web interface."

## Evidence on Hand

Real and verifiable:

- Ten working `src/` modules, `cli.py`, `dashboard/app.py`, `tests/`, and the full Studio implementation.
- The Studio demo dataset is **explicitly synthetic and deterministic** (`demo_data()`, seed 42), labeled `SAMPLE DATA` in the interface, and described as "the synthetic retail sample" in the product's own guide copy.

Absent, and must not be fabricated by future work:

- No real users, customers, downloads, installs, or testimonials.
- No verified model-performance, accuracy, or benchmark results of any kind.
- No coverage figure. The README's `coverage 85%`, `Build Passing`, and star/fork badges are decorative and unverified.
- No pricing, hosted offering, or deployment commitments.
- No named third parties, partners, or case studies.

## Product Principles

1. **Nothing leaves the machine.** Analysis and modeling run locally and in memory; no account, third-party upload, or API key is ever required to get a result. Any feature that would need a remote call contradicts this and must be decided explicitly, never slipped in.
2. **Never oversell a result.** Model comparisons are judged against a dummy baseline on held-out data, findings are labeled exploratory, and association is never presented as causation.
3. **A legible answer beats a large feature list.** Discoveries come from statistical rules the user can follow rather than an opaque model. The same standard governs naming, copy, and error messages.
4. **One step to a first useful reading.** Import → profile → insights is the core path and must stay cheap: no config files, no schema declarations, and no required choices before the first result appears.
5. **Ship one coherent surface, not two half-built ones.** Studio is the canonical interface. The Streamlit dashboard is legacy, preserved in the repository but not extended.

## Accessibility & Inclusion

No formal standard (for example a WCAG level) has been declared, so none is claimed. Studio nonetheless ships an established set of practices that future work on that surface should not regress:

- A visible "Skip to content" link and a focusable `<main>`.
- `aria-label` on icon-only controls, `aria-expanded` on the navigation toggle, `aria-pressed` on segmented controls, `aria-labelledby` on dialogs, and `role="alert"` / `role="status"` on error banners and toasts.
- `:focus-visible` outlines on every interactive control.
- A `prefers-reduced-motion: reduce` block that disables animation and smooth scrolling.
- Touch targets raised at mobile breakpoints, and a print stylesheet that strips navigation chrome.
