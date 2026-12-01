# ModelMind

A Python and Streamlit workspace for exploring tabular data, training baseline models, comparing held-out performance, and understanding prediction errors.

## Problem statement

Moving between disconnected notebooks makes it difficult to compare models under consistent preprocessing and evaluation conditions. ModelMind provides a guided, session-based workflow that keeps the dataset, configuration, split, fitted models and results together. It is an educational and portfolio project, not an automated model-selection or production prediction service.

## Features

- **Dataset Explorer:** validated CSV upload, replacement/removal, bounded preview, column types and data-quality profiling.
- **Data Analysis:** interactive distributions, feature relationships and Pearson correlations.
- **Experiments:** configurable targets/features, training-only preprocessing, a shared holdout split and independent model training.
- **Model Arena:** metric-specific rankings, timing comparisons and score/speed trade-offs.
- **Insights:** native importance, coefficients, held-out permutation importance and prediction-error analysis.
- **Overview:** reflects the active dataset and prepared/trained experiment without fabricated data.

## ML workflow

1. Upload a CSV and inspect quality warnings, feature types and distributions.
2. Choose classification or regression, a target, input features and numerical/categorical assignments.
3. Configure imputation, scaling, test fraction and random seed.
4. Prepare the split. Preprocessing fits only on training rows; test rows are transformed with that fitted preprocessor.
5. Select models and explicitly start training. Every selected model uses the same split. Model-specific failures do not stop subsequent models.
6. Compare stored results in Arena and inspect feature influence and held-out errors in Insights.

Default test fraction is 20% (configurable 5–50%); seed is 42. Classification stratification is used when feasible, with an explained fallback otherwise. A training split missing a target class is rejected. Missing targets are rejected unless the user explicitly chooses to drop those rows.

Numerical preprocessing supports mean, median or constant imputation and StandardScaler, MinMaxScaler or no scaling. Categorical preprocessing supports most-frequent or constant imputation and one-hot encoding with unseen categories ignored. Numerical feature infinities are treated as missing. The target is never imputed or included as an input feature.

### Supported algorithms

| Classification | Regression |
| --- | --- |
| Logistic Regression | Linear Regression |
| Decision Tree Classifier | Ridge Regression |
| Random Forest Classifier | Decision Tree Regressor |
| K-Nearest Neighbors | Random Forest Regressor |
| RBF Support Vector Classifier | K-Nearest Neighbors Regressor |

Defaults include 100 random-forest trees, up to five KNN neighbors (reduced for tiny training sets), logistic regression with 1,000 maximum iterations, and ridge alpha 1. SVC probability estimation is enabled and SVC is limited to 10,000 training rows. There is no hyperparameter tuning.

### Evaluation metrics

- **Classification:** accuracy, macro precision/recall/F1, confusion matrix, per-class report and ROC-AUC where valid. Macro averages weight trained classes equally; undefined per-class values are zero. Binary ROC-AUC identifies its positive label; multiclass ROC-AUC uses macro one-vs-rest probabilities. Missing test classes or invalid scores produce an unavailability reason.
- **Regression:** MAE, MSE, RMSE and R². R² is unavailable for fewer than two test rows or constant test targets. Nonfinite or unrepresentable metrics are unavailable with reasons.
- **Timing:** estimator training and prediction wall-clock durations exclude preprocessing and metric calculation. Classification prediction time also includes probability generation.

Arena ranks higher scores first for classification metrics and R², and lower scores first for MAE/MSE/RMSE. Exact ties share ranks; unavailable scores are unranked. A leader on one metric is not claimed to be best overall. Score and timing charts use separate axes.

### Explainability methods

- **Trees:** native impurity-reduction importance on transformed training features. High-cardinality and correlated features affect interpretation.
- **Linear models:** signed coefficients with transformed names, scaling context and class-specific vectors where applicable. Magnitudes across incompatible scales are not directly comparable; coefficients are not causal effects.
- **Other supported predictors:** explicit permutation importance through the fitted raw-input pipeline, at most 500 reproducibly sampled test rows, 10 selected inputs and three repeats. Scores are accuracy or negative MAE. Repeat SD is shuffle variability, not a confidence interval. Sampled explanation scores never replace full-test metrics.
- **Classification errors:** stored per-class metrics, actual/predicted breakdowns, misclassified examples, and binary false positives/negatives with explicit labels.
- **Regression errors:** largest absolute errors, residual summaries, over/underprediction counts and up to four target quantile ranges when at least 20 finite rows and four distinct target values exist. Comparisons require two ranges with at least five rows each.

Observations are generated by deterministic calculations, not an LLM. Input values are hidden in error previews unless explicitly selected. No explanation refits or retrains a model. Invalid numeric summaries or range boundaries are reported as unavailable rather than displayed as infinity.

## Architecture

```text
main.py                     Streamlit entry point and page routing
.streamlit/config.toml      Dark theme and application configuration
src/config.py               Navigation definitions
src/views/                  Thin page modules
src/ui/                     Controls, presentation and existing styles
src/datasets/               CSV validation, profiling, quality and session lifecycle
src/eda/                    EDA calculations and Plotly charts
src/ml/                     Preprocessing, model engines, Arena and Insights
tests/                      Unit tests and Streamlit AppTest checks
```

The active dataset lives in Streamlit session state and owns its prepared experiment. Prepared data retains raw/transformed splits, row positions, the fitted preprocessor and latest classification/regression results. Successful model results contain fitted inference pipelines and evaluation outputs.

Navigation preserves state. Identical uploads reuse the dataset; replacement commits only after validation. Replacing/removing the dataset discards its experiment. Configuration edits hide incompatible previews until a new configuration is successfully prepared; Arena/Insights explicitly identify the stored run. Retraining replaces the current run and immediately clears obsolete Insights caches. Active explanations are cached per fitted result and selected options. EDA retains up to eight cached summaries.

Data and models are not intentionally written to disk. There is no database, cross-user cache or persistent experiment history. Browser reloads, new sessions and server restarts may discard work.

## Tech stack

Python, Streamlit, Pandas, NumPy, Scikit-learn and Plotly. Direct dependencies are listed in requirements.txt; required transitive dependencies are installed by pip. No frontend build process or external font service is required.

## Installation

The existing Windows environment has been tested with **Python 3.14.7**, Streamlit **1.61.0**, Pandas **3.1.1**, NumPy **2.5.5**, Scikit-learn **1.9.1** and Plotly **6.9.0**. Other Python/package combinations and a clean Linux installation have not been verified. requirements.txt pins Streamlit but permits ranges for other dependencies; a new install may resolve different versions.

From the project root on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run main.py
```

Equivalent macOS/Linux commands (not verified on those platforms):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run main.py
```

Open http://localhost:8501. Run from the project root so Streamlit loads its configuration. Stop the server with Ctrl+C. Verify that the Python executable used to create the environment matches the version you intend to test/deploy.

## Dataset guidance and limits

Upload comma-separated CSV with a header and at least one data row:

- Maximum **10 MiB**, **250,000 rows**, **500 columns**, and **2,000,000 cells**.
- UTF-8 (optional BOM) and BOM-marked UTF-16 are detected automatically; Windows-1252 is an explicit alternative.
- Empty files, malformed rows, unsupported formats and decoding errors are rejected. Duplicate/blank column names are renamed with a displayed mapping.
- Only empty fields become missing values; literal NA, N/A and NULL remain text.
- Pandas infers storage types. Numeric-looking values can lose leading-zero formatting. Feature roles are estimates and should be reviewed.
- Preview is bounded to 500 rows and 50 selected columns.
- One-hot expansion above 20,000 estimated training features is rejected. Preprocessing preview is bounded to 25 rows by 50 columns.
- Scatter plots use at most 5,000 reproducibly sampled rows; evaluation metrics use the complete test split.
- Random splits assume independent observations. Review duplicate entities, identifiers, temporal dependence and target-derived input columns yourself.

Quality checks include missingness, duplicate rows, constants, potential identifiers, high cardinality and suspicious types. Default warning thresholds are 30% missingness; 98% uniqueness with at least 20 observations for near-unique identifier heuristics; at least 50 categories and 50% uniqueness for high cardinality; and 90% matching text for type concerns. These are review aids, not automatic cleaning rules.

## Testing and QA

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m compileall -q src tests main.py
.\.venv\Scripts\python -m pip check
```

Tests cover dataset lifecycle, quality, EDA, preprocessing, both model engines, Arena, Insights and selected UI flows. AppTest navigation checks assert the destination page and page-specific content. AppTest does not replace browser visual verification.

Browser visual QA and deployment have **not been completed**. Manual checks still include responsive layouts, keyboard navigation, drag-and-drop upload, chart readability, real HTTP startup and hosted memory/concurrency behavior.

## Screenshots

Screenshots have not yet been captured. Planned captures:

- Overview and Dataset Explorer
- Data Analysis and experiment setup
- Classification/regression results
- Model Arena and Insights

These are placeholders, not claims of completed visual QA.

## Limitations

- One current session experiment; no persistent history, export or serving endpoint.
- No tuning, cross-validation, time/group-aware splits, text/date feature engineering or multi-output regression.
- No LLM, SHAP, causal inference, fairness assessment or confidence intervals.
- Single holdout estimates can be biased by repeated model/feature selection against that same test set.
- Correlated features, scaling and encoding complicate feature-influence interpretation.
- Synchronous local training has no cancellation or hard timeout. Accepted datasets can still require substantial CPU/memory, especially with many target classes or encoded features.
- Floating-point limits remain; unsafe descriptive results and invalid target ranges are unavailable with explanations.
- Framework-specific CSS selectors and the AppTest custom-route workaround should be rechecked when upgrading Streamlit.

## Deployment readiness

No deployment has been performed. Before deployment, verify a fresh environment with the intended Python/dependency versions, measure representative memory/runtime, finish browser QA, and prepare a reviewed source repository that excludes private data, secrets, environments and generated artifacts.

For a small-data portfolio demo, Streamlit Community Cloud is a candidate: use main.py as the entry point and include requirements.txt plus .streamlit/config.toml. Hosted compatibility/resource usage remains unverified, and deployment requires separate approval.
