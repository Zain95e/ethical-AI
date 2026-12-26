"""Fail if benchmark assets are unusable or the privacy checks miss obvious PII in this image."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd

from app.routers.models import _MODELS_BASE, BENCHMARK_MODELS
from app.services.dataset_seeder import BenchmarkDatasetSeeder as Seeder
from app.validators.hipaa_checker import HIPAAChecker
from app.validators.privacy_validator import PrivacyValidator

for key, info in BENCHMARK_MODELS.items():
    dataset = Seeder.BENCHMARK_DATASETS[info["dataset_key"]]
    rows = pd.read_csv(Seeder._BASE / dataset["filename"], nrows=5)
    model = joblib.load(_MODELS_BASE / info["filename"])  # also reads plain pickles
    assert len(model.predict(rows[info["feature_columns"]])) == len(rows), key
    print("ok", key)

people = pd.DataFrame({
    "contact": [f"user{i}@example.com" for i in range(50)],
    "info": [f"555-123-{4000 + i}" for i in range(50)],
    "group": ["a", "b"] * 25,
})
privacy = PrivacyValidator(people)
found = {r.column_name for r in privacy.detect_pii() if r.is_pii}
assert {"contact", "info"} <= found, f"PII missed, found only {found}"
privacy.suggest_generalization("group")  # k-anonymity crashed here on pandas 3
assert not HIPAAChecker(people).check().overall_passed, "HIPAA check passed data with emails"
print("ok privacy checks")
