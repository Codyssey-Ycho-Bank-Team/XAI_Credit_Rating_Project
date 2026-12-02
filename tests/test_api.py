"""src/api 테스트. 데이터(data/) 없이 저장소의 models/, docs/ 파일만으로 돈다.
신청 건 테스트는 임시 폴더의 SQLite 파일을 써서 실제 DB(data/app/)를 건드리지 않는다."""

import ast
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import service
from src.api.main import app
from src.config import FINAL_MODEL_NAME
from src.storage import applications

RISKY = {
    "RevolvingUtilizationOfUnsecuredLines": 0.95, "age": 29, "NumberOfTime30-59DaysPastDueNotWorse": 3,
    "DebtRatio": 0.8, "MonthlyIncome": 2500, "NumberOfOpenCreditLinesAndLoans": 3,
    "NumberOfTimes90DaysLate": 2, "NumberRealEstateLoansOrLines": 0,
    "NumberOfTime60-89DaysPastDueNotWorse": 1, "NumberOfDependents": 2,
    "telecom_payment_rate": 0.55, "utility_payment_rate": 0.5, "spending_consistency": 40,
    "regular_payment_count": 2, "app_login_frequency": 3,
}
SAFE = {
    **RISKY, "age": 58, "MonthlyIncome": 9000, "DebtRatio": 0.2, "RevolvingUtilizationOfUnsecuredLines": 0.05,
    "NumberOfTime30-59DaysPastDueNotWorse": 0, "NumberOfTimes90DaysLate": 0, "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 0, "NumberRealEstateLoansOrLines": 1, "NumberOfOpenCreditLinesAndLoans": 8,
    "telecom_payment_rate": 0.98, "utility_payment_rate": 0.97, "spending_consistency": 85,
    "regular_payment_count": 9, "app_login_frequency": 18,
}
DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "src" / "dashboard"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """신청 건 DB를 테스트마다 새 임시 파일로 바꾼다."""
    monkeypatch.setattr(applications, "DB_PATH", tmp_path / "applications.db")


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "healthy"
    assert set(body) == {"status", "model_version", "timestamp"}
    assert body["model_version"] == FINAL_MODEL_NAME == "xgboost_reweighted_v1.0"


def test_predict_ranges(client):
    body = client.post("/predict", json=RISKY).json()
    assert 0 <= body["credit_score"] <= 1000
    assert 0 <= body["default_probability"] <= 1
    assert body["approval_status"] in {"APPROVED", "REJECTED"}
    assert body["risk_grade"] in list("ABCDE")


def test_predict_risky_rejected_safe_approved(client):
    assert client.post("/predict", json=RISKY).json()["approval_status"] == "REJECTED"
    safe = client.post("/predict", json=SAFE).json()
    assert safe["approval_status"] == "APPROVED"
    assert safe["risk_level"] == "LOW"


def test_predict_thin_filer_accepts_missing_late_columns(client):
    thin = {**RISKY, "NumberOfTime30-59DaysPastDueNotWorse": None, "NumberOfTimes90DaysLate": None,
            "NumberOfTime60-89DaysPastDueNotWorse": None}
    body = client.post("/predict", json=thin).json()
    assert body["is_thin_filer"] is True


def test_predict_rejects_invalid_input(client):
    assert client.post("/predict", json={**RISKY, "telecom_payment_rate": 1.5}).status_code == 422
    assert client.post("/predict", json={k: v for k, v in RISKY.items() if k != "age"}).status_code == 422


def test_grade_follows_score():
    assert service.risk_grade(950) == ("A", "LOW")
    assert service.risk_grade(700) == ("C", "MEDIUM")
    assert service.risk_grade(499) == ("E", "HIGH")
    assert service.credit_score(0.0) == 1000 and service.credit_score(1.0) == 0


def test_credit_score_rounds_down_so_rejected_is_grade_e() -> None:
    """점수는 내림: 부도 확률 0.5004(거절)는 499.6점 -> 499점 E등급. 반올림이면 500점 D등급이 되어 판정과 어긋난다."""
    assert service.credit_score(0.5004) == 499 and service.risk_grade(499)[0] == "E"
    assert service.credit_score(0.4996) == 500 and service.risk_grade(500)[0] == "D"
    assert service.credit_score(0.1234) == 876   # 876.6 -> 876


def test_explain_local_rejected_has_three_or_more_reasons_and_waterfall(client: TestClient) -> None:
    body = client.post("/explain/local", json=RISKY).json()
    assert body["approval_status"] == "REJECTED"
    assert len(body["rejection_reasons"]) >= 3   # 규제 대응: 거절 시 3개 이상
    for reason in body["rejection_reasons"]:
        assert {"feature", "current_value", "shap_contribution", "explanation"} <= set(reason)
    assert body["waterfall_plot"]
    assert "summary_plot" not in body and "dependence_plots" not in body   # 전역 그림은 /explain/global


def test_explain_global_importance_and_dependence(client: TestClient) -> None:
    body = client.get("/explain/global").json()
    importance = body["importance"]
    assert len(importance) == 22
    assert [r["share"] for r in importance] == sorted((r["share"] for r in importance), reverse=True)
    assert sum(r["share"] for r in importance) == pytest.approx(1.0)
    assert body["group_share"]["alternative"] + body["group_share"]["traditional"] == pytest.approx(1.0)
    assert [d["rank"] for d in body["dependence"]] == [1, 2]
    assert [d["feature"] for d in body["dependence"]] == [r["feature"] for r in importance[:2]]   # 그림 이름표 = 1·2위
    assert all(d["image"] for d in body["dependence"]) and body["summary_plot"]


def test_review_stats_counts_add_up(client: TestClient) -> None:
    s = client.get("/review-stats").json()
    assert s["approved_count"] + s["rejected_count"] == s["n"]
    assert sum(g["total"] for g in s["grades"]) == s["n"]
    assert all(g["thin_filer"] + g["normal"] == g["total"] for g in s["grades"])
    grade_e = next(g for g in s["grades"] if g["grade"] == "E")
    assert grade_e["total"] == s["rejected_count"]   # 점수 내림: E등급 = 거절
    assert sum(r["count"] for r in s["top1_reasons"]) == s["rejected_count"]
    assert s["model"] == FINAL_MODEL_NAME


def test_fairness_attributes(client: TestClient) -> None:
    gender = client.get("/fairness").json()
    age = client.get("/fairness", params={"attribute": "age_band"}).json()
    assert gender["attribute"] == "gender" and set(gender["group_approval_rates"]) == {"male", "female"}
    assert set(age["group_approval_rates"]) == {"20-34", "35-54", "55+"}
    assert age["is_fair"] == all(age["checks"].values())
    assert age["model"] == FINAL_MODEL_NAME   # 최종 모델(완화 후) 기준
    assert 0 < gender["threshold"] < 1 and gender["n_test"] > 0
    assert client.get("/fairness", params={"attribute": "race"}).status_code == 422


def test_mitigation_has_before_after_auc(client: TestClient) -> None:
    body = client.get("/fairness/mitigation", params={"attribute": "age_band"}).json()
    for stage in ("before", "after"):
        assert {"di_ratio", "tpr_diff", "fpr_diff", "auc"} <= set(body[stage])
    assert body["auc_drop"] == pytest.approx(body["before"]["auc"] - body["after"]["auc"], abs=1e-3)
    # 완화 후 = 최종 모델이라 /metrics의 AUC와 같아야 한다 (화면이 소수 3자리로 보여도 0.854로 같게)
    assert body["after"]["auc"] == pytest.approx(client.get("/metrics").json()["auc"], abs=1e-6)


def test_metrics_keys(client: TestClient) -> None:
    body = client.get("/metrics").json()
    assert {"auc", "ks", "precision", "recall", "f1", "psi", "confusion_matrix"} <= set(body)
    assert body["meets_target"]["auc"] == (body["auc"] >= 0.78)
    assert body["model"] == FINAL_MODEL_NAME
    assert len(body["roc_curve"]["fpr"]) > 2
    assert "review_stats" not in body and "shap_global" not in body   # /review-stats, /explain/global로 나눔


def test_anova_tukey_only_when_significant(client):
    body = client.get("/anova").json()
    for key in ("test_1_feature_group", "test_2_algorithm"):
        test = body[key]
        assert {"f_statistic", "p_value", "effect_size_eta_squared", "interpretation"} <= set(test)
        assert bool(test["post_hoc_tukey"]) == test["is_significant"]


def test_application_flow_apply_review_result(client: TestClient, temp_db: None) -> None:
    """고객 신청 -> 대기 목록 -> 심사 실행(API가 계산·저장) -> 결과 조회. 같은 신청은 다시 심사할 수 없다."""
    created = client.post("/applications", json={"name": "장서영", "age": 29, "dependents": 2, "monthly_income": 2500})
    assert created.status_code == 201
    app_ = created.json()
    assert app_["status"] == "대기" and app_["masked_name"] == "장*영" and app_["predict"] is None
    assert app_["applied_at"].endswith("+09:00")   # 한국 시간으로 저장 (Docker 컨테이너 시계는 UTC)
    rows = client.get("/applications").json()
    assert [a["id"] for a in rows] == [app_["id"]]
    assert rows[0]["dependents"] == 2 and rows[0]["monthly_income"] == 2500   # 심사 대기 목록 표의 열

    reviewed = client.post(f"/applications/{app_['id']}/review", json={"customer": RISKY, "reviewer": "담당 심사역"})
    assert reviewed.status_code == 200
    body = reviewed.json()
    assert body["status"] == "거절" and body["reviewer"] == "담당 심사역" and body["decided_at"].endswith("+09:00")
    assert body["predict"]["risk_grade"] == "E" and body["predict"]["model_version"] == FINAL_MODEL_NAME
    assert body["explain"]["waterfall_plot"] and body["customer_input"]["DebtRatio"] == RISKY["DebtRatio"]
    assert client.get(f"/applications/{app_['id']}").json()["status"] == "거절"
    again = client.post(f"/applications/{app_['id']}/review", json={"customer": RISKY, "reviewer": "담당 심사역"})
    assert again.status_code == 409


def test_application_not_found_and_invalid_input(client: TestClient, temp_db: None) -> None:
    assert client.get("/applications/A-0000-9999").status_code == 404
    assert client.post("/applications/A-0000-9999/review", json={"customer": RISKY, "reviewer": "x"}).status_code == 404
    assert client.post("/applications", json={"name": "  ", "age": 30}).status_code == 422
    assert client.post("/applications", json={"name": "홍길동", "age": 15}).status_code == 422


def test_predict_under_two_seconds(client):
    import time
    start = time.perf_counter()
    client.post("/predict", json=RISKY)
    assert time.perf_counter() - start < 2


def test_dashboard_does_not_import_model_libraries():
    """MSA: 대시보드는 모델 파일·SHAP·통계 라이브러리를 쓰지 않고 API로만 통신한다."""
    forbidden = {"joblib", "pickle", "shap", "fairlearn", "scipy", "sklearn", "xgboost", "lightgbm", "src"}
    for path in DASHBOARD_DIR.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                assert name.split(".")[0] not in forbidden, f"{path.name}: {name}"
