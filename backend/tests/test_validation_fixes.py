"""Regression tests for explanations, privacy checks, text encoding and reports."""

import io
import json
import uuid
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.models.dataset import Dataset
from app.models.ml_model import MLModel
from app.models.project import Project
from app.models.requirement import Requirement
from app.models.user import User, UserRole
from app.models.validation import Validation, ValidationStatus
from app.models.validation_suite import ValidationSuite
from app.routers.remediation import _build_privacy_steps
from app.services.model_loader import (
    SklearnModelWrapper, UniversalModelLoader, encode_text_features,
)
from app.services.report_generator import ReportGenerator
from app.tasks.validation_tasks import (
    _drop_sensitive_if_unused, _held_out_metrics, _prepare_transparency_inputs, is_positive_label,
)
from app.validators.explainability_engine import ExplainabilityEngine
from app.validators.privacy_validator import PrivacyValidator


# ── 1. LIME data in the report ──────────────────────────────────────────

def _fake_result(value):
    return SimpleNamespace(
        scalar_one_or_none=lambda: value,
        scalars=lambda: SimpleNamespace(all=lambda: []),
    )


async def test_report_returns_lime_explanations(tmp_path, monkeypatch):
    monkeypatch.setattr("app.services.report_generator.settings.mlflow_artifact_location", str(tmp_path))
    artifacts = tmp_path / "7" / "run1" / "artifacts"
    artifacts.mkdir(parents=True)
    lime = [{"sample_index": 3, "predicted_label": 1, "feature_contributions": {"age": 0.4}}]
    (artifacts / "lime_explanations.json").write_text(json.dumps({"lime_explanations": lime, "explanation_fidelity": 0.9}))

    suite = SimpleNamespace(
        id=uuid.uuid4(), fairness_validation_id=None, transparency_validation_id=uuid.uuid4(),
        privacy_validation_id=None, started_at=None, overall_passed=True,
        model=SimpleNamespace(name="M", project_id=uuid.uuid4()), dataset=SimpleNamespace(name="D"),
    )
    answers = iter([suite, SimpleNamespace(status="completed", mlflow_run_id="run1"), None])

    class FakeDb:
        async def execute(self, _query):
            return _fake_result(next(answers))

    report = await ReportGenerator(FakeDb()).generate_validation_report(suite.id)

    assert report["validations"]["transparency"]["lime_explanations"] == lime
    assert report["validations"]["transparency"]["explanation_fidelity"] == 0.9
    assert report["requirement_ids"]["accountability"] == "ER-04"


def test_excel_report_keeps_user_text_as_text():
    content = ReportGenerator(db=None).generate_excel_report({
        "project_name": "=1+1",
        "validations": {
            "fairness": {"status": "completed", "results": [
                {"metric_name": "demographic_parity_ratio", "metric_value": 0.9, "threshold": 0.8, "passed": True},
            ]},
            "privacy": {"status": "completed", "overall_passed": False, "report": {
                "differential_privacy": {"measured_epsilon": 7.0, "target_epsilon": 1.0, "budget_satisfied": False},
            }},
        },
        "recommendations": ["Check it"],
    })
    book = load_workbook(io.BytesIO(content))
    assert book["Summary"]["B2"].value == "=1+1" and book["Summary"]["B2"].data_type != "f"
    assert [row[0].value for row in book["Requirements"].iter_rows(min_row=2)] == ["ER-01", "ER-02", "ER-03", "ER-04"]
    assert book["Fairness"]["C2"].value == 0.9
    assert book["Privacy"]["B2"].value == "Estimated Privacy Risk Score (heuristic)"


# ── 2 and 3. SHAP and LIME ──────────────────────────────────────────────

@pytest.fixture(scope="module")
def engine_and_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] - X[:, 1] > 0).astype(int)
    model = SklearnModelWrapper(RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y))
    return ExplainabilityEngine(model, X[:60], ["age", "age_group", "income"]), X, model


def test_local_shap_adds_up_to_predicted_class_probability(engine_and_data):
    engine, X, model = engine_and_data
    predictions = model.predict(X)
    rows = [int(np.flatnonzero(predictions == c)[0]) for c in (0, 1)]
    for row, exp in zip(rows, engine.explain_local_shap(X, rows)):
        expected = model.predict_proba(X[row:row + 1])[0][predictions[row]]
        assert exp.base_value + sum(exp.feature_contributions.values()) == pytest.approx(expected, abs=1e-6)
        assert exp.prediction_probability == pytest.approx(expected)
        assert expected >= 0.5


@pytest.mark.parametrize("as_list", [True, False])
def test_local_shap_supports_both_shap_output_formats(engine_and_data, as_list):
    engine, X, model = engine_and_data
    row = int(np.flatnonzero(model.predict(X) == 1)[0])
    per_class = [np.array([[-1.0, -2.0, -3.0]]), np.array([[1.0, 2.0, 3.0]])]
    fake = SimpleNamespace(
        shap_values=lambda _x: per_class if as_list else np.stack(per_class, axis=-1),
        expected_value=np.array([0.7, 0.3]),
    )
    test_engine = ExplainabilityEngine(model, X[:10], engine.feature_names)
    test_engine._shap_explainer = fake
    exp = test_engine.explain_local_shap(X, [row])[0]
    assert list(exp.feature_contributions.values()) == [1.0, 2.0, 3.0]
    assert exp.base_value == 0.3


def test_lime_keeps_similar_feature_names_apart(engine_and_data):
    engine, X, model = engine_and_data
    row = int(np.flatnonzero((X[:, 0] > 1) & (X[:, 1] < -1))[0])
    exp = engine.explain_local_lime(X, [row])[0]
    assert set(exp.feature_contributions) == {"age", "age_group", "income"}
    # Both features push towards class 1 here, and both matter far more than income
    assert exp.feature_contributions["age"] > abs(exp.feature_contributions["income"])
    assert exp.feature_contributions["age_group"] > abs(exp.feature_contributions["income"])
    assert exp.prediction_probability == pytest.approx(model.predict_proba(X[row:row + 1])[0].max())


# ── 5. Model card metrics ───────────────────────────────────────────────

def test_model_card_metric_source(engine_and_data):
    engine, X, model = engine_and_data
    card = engine.generate_model_card(X, model.predict(X))
    assert card["metrics_source"] == "uploaded data, not a held-out test"
    assert card["evaluation_data"]["n_samples"] == 200

    record = SimpleNamespace(model_metadata={"benchmark": True, "model_key": "model_4_heart_gbm"})
    card = engine.generate_model_card(X, model.predict(X), held_out_metrics=_held_out_metrics(record))
    assert card["metrics_source"] == "held-out test set"
    assert card["performance_metrics"]["accuracy"] == pytest.approx(0.8167, abs=1e-3)
    assert _held_out_metrics(SimpleNamespace(model_metadata={})) is None


# ── 6. l-diversity ──────────────────────────────────────────────────────

def test_l_diversity_rejects_sensitive_quasi_identifier():
    validator = PrivacyValidator(pd.DataFrame({"sex": ["M", "F"] * 5, "zip": [1, 2] * 5}))
    config = {"quasi_identifiers": ["sex", "zip"], "sensitive_attribute": "sex"}
    with pytest.raises(ValueError, match="both the sensitive attribute and a quasi-identifier"):
        validator.check_l_diversity(**config)
    with pytest.raises(ValueError, match="both the sensitive attribute and a quasi-identifier"):
        validator.validate({"pii_detection": False, "l_diversity": {"l": 2, **config}})


# ── 10. Violating group counts ───────────────────────────────────────────

def test_violating_group_counts_are_not_capped():
    # 12 groups of 2 rows, each with a single diagnosis, plus one group that passes both checks
    df = pd.DataFrame({
        "zip": [z for z in range(12) for _ in range(2)] + [99] * 5,
        "diagnosis": ["flu"] * 24 + ["flu", "cold", "flu", "cold", "flu"],
    })
    report = PrivacyValidator(df).validate({
        "pii_detection": False,
        "k_anonymity": {"k": 5, "quasi_identifiers": ["zip"]},
        "l_diversity": {"l": 2, "quasi_identifiers": ["zip"], "sensitive_attribute": "diagnosis"},
    })
    k_result, l_result = report.k_anonymity.to_dict(), report.l_diversity.to_dict()
    assert (k_result["violating_groups_count"], k_result["total_groups"]) == (12, 13)
    assert (l_result["violating_groups_count"], l_result["total_groups"]) == (12, 13)
    assert len(k_result["violating_groups"]) == 5
    assert sum("violating groups: 12)" in r for r in report.recommendations) == 2


# ── 8. Text columns ─────────────────────────────────────────────────────

TRAIN = pd.DataFrame({"city": ["A", "B", "C"] * 20, "n": np.arange(60) % 7})
LABELS = (TRAIN["city"] == "B").astype(int)


def _pipeline():
    return Pipeline([
        ("prep", ColumnTransformer([
            ("cat", Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["city"]),
            ("num", StandardScaler(), ["n"]),
        ])),
        ("clf", LogisticRegression(C=100)),
    ]).fit(TRAIN, LABELS)


def test_pipeline_with_encoder_gets_raw_text():
    model = SklearnModelWrapper(_pipeline())
    data = pd.DataFrame({"note": ["x", "y"], "n": [1, 2], "city": ["B", "A"]})
    encoded = encode_text_features(data, model)
    assert list(encoded["city"]) == ["B", "A"]
    assert "note" not in encoded  # unused text column is dropped, not an error
    assert list(model.predict(encoded)) == [1, 0]


def test_explanations_work_for_raw_text_pipeline():
    wrapper = SklearnModelWrapper(_pipeline())
    df = TRAIN.iloc[::-1].reset_index(drop=True).assign(y=LABELS.iloc[::-1].to_numpy())
    X, y, model, categories = _prepare_transparency_inputs(df, "y", wrapper)
    assert list(model.predict(X.values)) == list(wrapper.predict(df[["city", "n"]]))
    engine = ExplainabilityEngine(model, X.values, list(X.columns), categorical_names=categories)
    for exp in (engine.explain_local_shap(X.values, [1])[0], engine.explain_local_lime(X.values, [1])[0]):
        assert exp.prediction == 1
        assert exp.feature_contributions["city"] > abs(exp.feature_contributions["n"])


def test_saved_training_mapping_is_used(tmp_path):
    mapping = {"city": {"A": 2, "B": 0, "C": 1}}
    codes = TRAIN.assign(city=TRAIN["city"].map(mapping["city"]))
    path = tmp_path / "model.joblib"
    joblib.dump({"model": LogisticRegression().fit(codes, LABELS), "category_mappings": mapping}, path)
    model = UniversalModelLoader.load(path)

    data = pd.DataFrame({"city": ["A", " B", "C"], "n": [1, 2, 3], "sex": ["M", "F", "M"]})
    assert list(encode_text_features(data, model)["city"]) == [2, 0, 1]
    with pytest.raises(ValueError, match="not in the training mapping.*Z"):
        encode_text_features(pd.DataFrame({"city": ["Z"], "n": [1]}), model)


def test_text_without_encoder_or_mapping_is_a_clear_error():
    codes = TRAIN.assign(city=TRAIN["city"].map({"A": 0, "B": 1, "C": 2}))
    for train in (codes, codes.to_numpy()):  # with and without stored column names
        model = SklearnModelWrapper(LogisticRegression().fit(train, LABELS))
        with pytest.raises(ValueError, match="no saved training mapping"):
            encode_text_features(TRAIN.copy(), model)
        # Extra text column next to a complete numeric dataset is ignored
        extra = codes.assign(sex="M")[["sex", "city", "n"]]
        assert list(encode_text_features(extra, model).columns) == ["city", "n"]


def test_text_target_is_not_numbered_by_order():
    model = SklearnModelWrapper(LogisticRegression().fit(TRAIN[["n"]], LABELS))
    df = pd.DataFrame({"n": [1, 2, 3], "y": ["Yes", "No", "Yes"]})
    assert list(_prepare_transparency_inputs(df, "y", model)[1]) == [1, 0, 1]
    with pytest.raises(ValueError, match="Cannot match text labels"):
        _prepare_transparency_inputs(df.assign(y=["good", "bad", "good"]), "y", model)


# ── 9 and 6. API endpoints (need the test database) ─────────────────────

async def test_transparency_and_privacy_endpoints(auth_client, db_session, test_user, tmp_path):
    model_path, data_path = tmp_path / "model.joblib", tmp_path / "data.csv"
    joblib.dump(_pipeline(), model_path)
    TRAIN.assign(y=LABELS).to_csv(data_path, index=False)

    project = Project(name="P", owner_id=test_user.id)
    db_session.add(project)
    await db_session.commit()
    model = MLModel(project_id=project.id, name="M", file_path=str(model_path), file_size=1,
                    model_type="sklearn", uploaded_by_id=test_user.id, model_metadata={})
    dataset = Dataset(project_id=project.id, name="D", file_path=str(data_path), row_count=60,
                      column_count=3, columns=["city", "n", "y"], uploaded_by_id=test_user.id)
    db_session.add_all([model, dataset])
    await db_session.commit()

    body = {"model_id": str(model.id), "dataset_id": str(dataset.id), "sample_size": 20}
    response = await auth_client.post("/api/v1/validate/transparency", json={**body, "target_column": "y"})
    assert response.status_code == 200, response.text
    assert response.json()["model_card"]["evaluation_data"]["n_samples"] == 60
    assert set(response.json()["global_importance"]) == {"city", "n"}
    response = await auth_client.post("/api/v1/validate/transparency", json=body)
    assert response.status_code == 400

    privacy = {"selected_checks": ["l_diversity"], "quasi_identifiers": ["city"], "sensitive_attribute": "city"}
    for url, payload in (
        ("/api/v1/validate/privacy", {"dataset_id": str(dataset.id), **privacy}),
        ("/api/v1/validate/all", {"dataset_id": str(dataset.id), "fairness_config": {},
                                  "transparency_config": {}, "privacy_config": privacy}),
    ):
        response = await auth_client.post(url, json=payload)
        assert response.status_code == 400 and "quasi-identifier" in response.text


# ── PII reporting, compliance report and access control ─────────────────

def test_detected_pii_reaches_reports_and_remediation():
    df = pd.DataFrame({"email": [f"a{i}@example.com" for i in range(20)], "n": range(20)})
    saved = PrivacyValidator(df).validate({"pii_detection": True}).to_dict()
    validations = {"privacy": {"status": "completed", "report": saved}}
    generator = ReportGenerator(db=None)
    assert "PII detection: 1 flagged column(s)" in generator._build_certificate_compliance_checks(validations)
    assert any("(email)" in r for r in generator._generate_recommendations(validations))
    assert "email" in _build_privacy_steps(saved)[0]["description"]


def test_failed_pii_check_is_not_a_pass():
    report = PrivacyValidator(pd.DataFrame({"n": range(5)})).validate(
        {"pii_detection": True, "custom_pii_patterns": {"bad": "("}}
    )
    assert not report.overall_passed
    checks = ReportGenerator(db=None)._build_certificate_compliance_checks(
        {"privacy": {"status": "completed", "report": report.to_dict()}}
    )
    assert "PII detection: no result (not run or failed)" in checks


async def test_compliance_report(auth_client, db_session, test_user):
    project = Project(name="P", owner_id=test_user.id)
    db_session.add(project)
    await db_session.commit()
    for suffix in ("", "/pdf"):
        response = await auth_client.get(f"/api/v1/reports/project/{project.id}/compliance{suffix}")
        assert response.status_code == 200, response.text


async def test_other_users_validation_data_is_blocked(auth_client, db_session, test_user):
    other = User(email=f"{uuid.uuid4().hex}@example.com", hashed_password="x", name="O", role=UserRole.USER, is_active=True)
    db_session.add(other)
    await db_session.commit()

    async def records(owner):
        project = Project(name="P", owner_id=owner.id)
        db_session.add(project)
        await db_session.commit()
        model = MLModel(project_id=project.id, name="M", file_path="x", file_size=1, model_type="sklearn",
                        uploaded_by_id=owner.id, model_metadata={})
        dataset = Dataset(project_id=project.id, name="D", file_path="x", row_count=1, column_count=1,
                          columns=["y"], uploaded_by_id=owner.id)
        db_session.add_all([model, dataset])
        await db_session.commit()
        validation = Validation(dataset_id=dataset.id, status=ValidationStatus.COMPLETED, progress=100)
        suite = ValidationSuite(dataset_id=dataset.id, status="completed", created_by_id=owner.id,
                                celery_task_id=str(uuid.uuid4()))
        db_session.add_all([validation, suite])
        await db_session.commit()
        return model, dataset, validation, suite

    model, my_dataset, my_validation, _ = await records(test_user)
    _, their_dataset, their_validation, their_suite = await records(other)
    assert (await auth_client.get(f"/api/v1/validate/{my_validation.id}")).status_code == 200

    configs = {"fairness_config": {}, "transparency_config": {}, "privacy_config": {"selected_checks": ["pii_detection"]}}
    responses = [
        await auth_client.get(f"/api/v1/validate/{their_validation.id}"),
        await auth_client.get(f"/api/v1/validate/task/{their_suite.celery_task_id}"),
        await auth_client.get(f"/api/v1/traceability/validation/{their_validation.id}/root-cause"),
        await auth_client.post("/api/v1/validate/all", json={"dataset_id": str(their_dataset.id), **configs}),
        await auth_client.post("/api/v1/validate/all", json={
            "dataset_id": str(my_dataset.id), "fairness_validation_id": str(their_validation.id), **configs}),
        await auth_client.post("/api/v1/validate/transparency", json={
            "model_id": str(model.id), "dataset_id": str(their_dataset.id), "target_column": "y"}),
        await auth_client.post("/api/v1/validate/fairness", json={
            "model_id": str(model.id), "dataset_id": str(their_dataset.id),
            "sensitive_feature": "y", "target_column": "y"}),
    ]
    requirement = Requirement(project_id=their_dataset.project_id, name="R", principle="privacy", specification={})
    db_session.add(requirement)
    await db_session.commit()
    responses.append(await auth_client.post("/api/v1/validate/all", json={
        "dataset_id": str(my_dataset.id), "requirement_ids": [str(requirement.id)], **configs}))
    assert [r.status_code for r in responses] == [403] * 8, [r.text for r in responses]
    assert (await auth_client.get(f"/api/v1/validate/task/{uuid.uuid4()}")).status_code == 404

    auth_client.headers.pop("Authorization")
    response = await auth_client.get(f"/api/v1/validate/task/{their_suite.celery_task_id}")
    assert response.status_code in (401, 403)


# ── Fairness inputs, PDF pages, dataset-only and invalid privacy runs ───

def test_prediction_only_fairness_keeps_sensitive_column_if_model_uses_it():
    df = pd.DataFrame({"n": np.arange(20) % 3, "sex": [0, 1] * 10})
    y = df["sex"]

    def columns(train):
        model = SklearnModelWrapper(LogisticRegression().fit(train, y))
        return list(_drop_sensitive_if_unused(df, "sex", model).columns)

    assert columns(df) == columns(df.to_numpy()) == ["n", "sex"]
    assert columns(df[["n"]]) == columns(df[["n"]].to_numpy()) == ["n"]


def test_negated_labels_are_not_positive():
    positive = ["Approved", "loan approved", ">50K", "Yes", "high income", "1"]
    negative = ["Not Approved", "not_approved", "Disapproved", "unapproved", "not yet approved",
                "non-approved", "Rejected", "<=50K", "No", "low", "0"]
    assert is_positive_label(pd.Series(positive)).all()
    assert not is_positive_label(pd.Series(negative)).any()


def test_long_pdf_keeps_every_line():
    lines = [f"line{i}" for i in range(100)] + ["word " * 40 + "END"]
    pdf = ReportGenerator(db=None)._simple_pdf_bytes("Title", lines)
    assert all(f"(line{i})".encode() in pdf for i in range(100)) and b"END) Tj" in pdf
    assert pdf.count(b"/Type /Page ") == 3 and b"/Count 3" in pdf


async def test_dataset_only_privacy_runs(auth_client, db_session, test_user, tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"email": [f"a{i}@example.com" for i in range(10)], "zip": [1] * 10}).to_csv(path, index=False)
    project = Project(name="P", owner_id=test_user.id)
    db_session.add(project)
    await db_session.commit()
    dataset = Dataset(project_id=project.id, name="D", file_path=str(path), row_count=10, column_count=2,
                      columns=["email", "zip"], uploaded_by_id=test_user.id)
    db_session.add(dataset)
    await db_session.commit()

    body = {"dataset_id": str(dataset.id), "selected_checks": ["k_anonymity"]}
    bad = await auth_client.post("/api/v1/validate/privacy", json={**body, "quasi_identifiers": ["nope"]})
    assert bad.status_code == 400
    ok = await auth_client.post("/api/v1/validate/privacy", json={**body, "quasi_identifiers": ["zip"]})
    assert ok.status_code == 200 and ok.json()["overall_passed"]  # PII check was not selected

    traces = (await auth_client.get(f"/api/v1/traceability/project/{project.id}/matrix")).json()["traces"]
    assert sorted(t["validation"]["status"] for t in traces) == ["completed", "failed"]
    assert all(t["model"] is None and t["dataset"]["name"] == "D" for t in traces)


async def test_fairness_endpoint_handles_extra_columns_and_text_labels(auth_client, db_session, test_user, tmp_path):
    model_path, data_path = tmp_path / "model.joblib", tmp_path / "data.csv"
    x = pd.DataFrame({"n": [0, 1] * 20})
    joblib.dump(LogisticRegression().fit(x, x["n"]), model_path)
    x.assign(extra=7, sex=["M", "M", "F", "F"] * 10, y=x["n"].map({0: "No", 1: "Yes"})).to_csv(data_path, index=False)
    project = Project(name="P", owner_id=test_user.id)
    db_session.add(project)
    await db_session.commit()
    model = MLModel(project_id=project.id, name="M", file_path=str(model_path), file_size=1,
                    model_type="sklearn", uploaded_by_id=test_user.id, model_metadata={})
    dataset = Dataset(project_id=project.id, name="D", file_path=str(data_path), row_count=40, column_count=4,
                      columns=["n", "extra", "sex", "y"], uploaded_by_id=test_user.id)
    db_session.add_all([model, dataset])
    await db_session.commit()
    response = await auth_client.post("/api/v1/validate/fairness", json={
        "model_id": str(model.id), "dataset_id": str(dataset.id), "sensitive_feature": "sex", "target_column": "y"})
    assert response.status_code == 200, response.text
    assert response.json()["metrics"]["equalized_odds_ratio"]["value"] == pytest.approx(1.0)
    response = await auth_client.post("/api/v1/validate/fairness-from-predictions", json={
        "dataset_id": str(dataset.id), "prediction_column": "n", "actual_column": "y", "sensitive_feature": "sex"})
    assert response.status_code == 200, response.text
