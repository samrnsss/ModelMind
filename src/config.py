"""Shared application identity and navigation; no data or ML behavior."""

APP_NAME = "ModelMind"

# Explicit paths keep routing understandable and independent of view contents.
VIEWS = (
    ("Overview", "overview", "src/views/overview.py"),
    ("Dataset Explorer", "dataset-explorer", "src/views/dataset_explorer.py"),
    ("Data Analysis", "data-analysis", "src/views/data_analysis.py"),
    ("Experiments", "experiments", "src/views/experiments.py"),
    ("Model Arena", "model-arena", "src/views/model_arena.py"),
    ("Insights", "insights", "src/views/insights.py"),
)
