"""src/models/export_dashboard.py 계산 함수와 대시보드 화면용 엔드포인트(/review-stats, /explain/global) 키 테스트 (데이터 없이 돈다)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.config import FEATURE_COLS, RISK_GRADES
from src.models.export_dashboard import grade_of, review_stats, shap_importance, top_reason


def test_grade_of_matches_config_bands():
    assert grade_of(950) == "A"
    assert grade_of(500) == "D"
    assert grade_of(499) == RISK_GRADES[-1][0]


def test_top_reason_skips_age_and_unset_flags():
    features = ["age", "is_income_missing", "DebtRatio", "telecom_payment_rate"]
    shap_row = np.array([0.9, 0.8, 0.3, -0.2])   # 나이가 가장 크지만 사유에서 제외, 표시 컬럼은 값이 0이라 제외
    assert top_reason(shap_row, {"is_income_missing": 0}, features) == "DebtRatio"
    assert top_reason(shap_row, {"is_income_missing": 1}, features) == "is_income_missing"
    assert top_reason(np.array([0.9, 0.0, 0.001, -0.2]), {}, features) is None   # 기여가 MIN_SHAP 이하면 사유 없음


def test_review_stats_counts():
    y = np.array([0, 0, 1, 1, 0, 0])
    proba = np.array([0.1, 0.52, 0.7, 0.2, 0.47, 0.9])   # 승인 = 0.5 미만 -> 0, 3, 4번
    thin = np.array([1, 0, 1, 0, 0, 1])
    top1 = [None, "DebtRatio", "DebtRatio", None, None, "age"]
    trad = np.array([0.6, 0.1, 0.7, 0.2, 0.4, 0.9])      # 전통 모델: 씬파일러 0번을 거절
    s = review_stats(y, proba, thin, top1, trad, threshold=0.5, near_band=0.05)

    assert s["approval_rate"] == pytest.approx(3 / 6)
    assert s["rejected_count"] == 3
    assert s["thin_filer_count"] == 3 and s["thin_filer_approval_rate"] == pytest.approx(1 / 3)
    assert s["near_threshold"]["count"] == 2                       # 0.52, 0.47
    assert sum(g["total"] for g in s["grades"]) == 6
    assert sum(r["count"] for r in s["top1_reasons"]) == 3
    assert s["top1_reasons"][0]["feature"] == "DebtRatio"
    assert s["approved_default_rate"]["all"] == pytest.approx(1 / 3)   # 승인 0, 3, 4번 중 3번만 부도
    assert s["alt_data_effect"]["traditional_approval_rate"] == pytest.approx(0.0)
    assert s["alt_data_effect"]["final_approval_rate"] == pytest.approx(1 / 3)


def test_review_stats_grade_e_equals_rejected() -> None:
    """점수 내림(src/models/scoring.py): 거절(부도 확률 0.5 초과)은 모두 E등급. 0.4996은 500점 D등급(승인)."""
    proba = np.array([0.5004, 0.4996, 0.9, 0.1])
    s = review_stats(np.zeros(4), proba, np.zeros(4), [None] * 4, proba, threshold=0.5)
    grades = {g["grade"]: g["total"] for g in s["grades"]}
    assert grades["E"] == s["rejected_count"] == 2
    assert grades["D"] == 1 and grades["A"] == 1


def test_shap_importance_shares_and_direction():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    shap_values = np.column_stack([X[:, 0] * 2, -X[:, 1], np.zeros(200)])   # 0번: 값↑ 위험↑, 1번: 값↑ 위험↓
    out = shap_importance(shap_values, X, ["DebtRatio", "telecom_payment_rate", "is_thin_filer"])
    rows = {r["feature"]: r for r in out["importance"]}
    assert out["importance"][0]["feature"] == "DebtRatio"
    assert sum(r["share"] for r in out["importance"]) == pytest.approx(1.0)
    assert rows["DebtRatio"]["direction"] == "up" and rows["telecom_payment_rate"]["direction"] == "down"
    assert rows["is_thin_filer"]["direction"] is None
    assert out["group_share"]["alternative"] == pytest.approx(rows["telecom_payment_rate"]["share"])


def test_dashboard_endpoints_have_screen_keys() -> None:
    """05 심사 통계(/review-stats)와 04 전체 항목별 영향도(/explain/global) 화면이 쓰는 키가 있는지."""
    with TestClient(app) as client:
        stats = client.get("/review-stats").json()
        assert {"near_threshold", "grades", "top1_reasons", "approved_default_rate", "alt_data_effect"} <= set(stats)
        impact = client.get("/explain/global").json()
        assert {"importance", "group_share", "sample_size", "dependence", "summary_plot"} <= set(impact)
        assert len(impact["importance"]) == len(FEATURE_COLS) == 22
