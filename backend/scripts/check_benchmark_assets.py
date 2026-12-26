"""Fail if a benchmark model or dataset is missing or unusable in this image."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd

from app.routers.models import _MODELS_BASE, BENCHMARK_MODELS
from app.services.dataset_seeder import BenchmarkDatasetSeeder as Seeder

for key, info in BENCHMARK_MODELS.items():
    dataset = Seeder.BENCHMARK_DATASETS[info["dataset_key"]]
    rows = pd.read_csv(Seeder._BASE / dataset["filename"], nrows=5)
    model = joblib.load(_MODELS_BASE / info["filename"])  # also reads plain pickles
    assert len(model.predict(rows[info["feature_columns"]])) == len(rows), key
    print("ok", key)
