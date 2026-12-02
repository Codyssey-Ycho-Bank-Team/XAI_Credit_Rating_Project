"""대시보드 심사역 화면용 결과를 저장한다. API(/metrics)는 이 파일만 읽는다 (데이터 불필요).

  models/review_stats_v1.0.json  05 심사 통계: Test 고객 22,500명을 신청 고객으로 보고 최종 모델(기준 DECISION_THRESHOLD)로
                                 심사한 승인율, 씬파일러 승인율, 등급별 고객 수, 거절 사유 1순위, 승인 고객의 실제 부도율,
                                 대안 데이터로 달라진 씬파일러 승인율 (전통 변수만 쓴 모델과 비교)
  models/shap_global_v1.0.json   04 전체 항목별 영향도: 변수 22개의 평균 |SHAP|, 비중, 방향(값이 클수록 위험 ↑/↓), 전통/대안 비중

계산 규칙
  - 거절 사유 1순위: src/explainer/reasons.py explain()과 같다 (부도 위험을 올린 변수 중 기여가 가장 큰 것,
    기여 MIN_SHAP 이하와 나이는 제외, 표시 컬럼은 값이 1일 때만)
  - 평균 |SHAP|: notebooks/08_shap_global.py와 같다 (Test 1,000명 샘플 seed 42, 방향 = 피처 값과 SHAP 값의 상관 부호)
  - 전통 변수만 쓴 모델: src/models/export_metrics.py의 씬파일러 uplift와 같은 방법으로 다시 학습한다 (약 30초)

실행 (프로젝트 루트에서, data/processed와 models/가 있어야 한다):
    python -X utf8 -m src.models.export_dashboard
"""

import json
from datetime import datetime

import numpy as np
import pandas as pd

from src.config import (
    ALT_COLS, CREDIT_SCORE_MAX, DECISION_THRESHOLD, FEATURE_GROUPS, MODEL_VERSION, NEAR_THRESHOLD_BAND, RANDOM_STATE,
    REVIEW_STATS_PATH, RISK_GRADES, SHAP_GLOBAL_PATH, TARGET,
)
from src.explainer.features import FEATURE_INFO, label
from src.explainer.reasons import EXCLUDED_FEATURES, MIN_SHAP

SHAP_SAMPLE = 1000    # 평균 |SHAP| 계산에 쓰는 Test 고객 수 (notebooks/08_shap_global.py와 같게)
TOP_REASONS = 7       # 거절 사유 1순위 표에 따로 보여줄 변수 수. 나머지는 '기타'로 묶는다
OTHER = "other"


# ---------------------------------------------------------------------------
# 계산 (데이터 없이 테스트할 수 있게 배열만 받는다)
# ---------------------------------------------------------------------------
def grade_of(score: int) -> str:
    """신용 점수 -> 등급 (API service.risk_grade와 같은 규칙, config.RISK_GRADES)."""
    for grade, lower, _ in RISK_GRADES:
        if score >= lower:
            return grade
    return RISK_GRADES[-1][0]


def top_reason(shap_row: np.ndarray, flags: dict[str, float], features: list[str]) -> str | None:
    """고객 1명의 거절 사유 1순위 변수 (explain()의 rejection_reasons[0]과 같은 규칙). 없으면 None.
    shap_row는 모델 출력(부도 쪽) 기준 SHAP: 양수 = 부도 위험을 올림."""
    for i in np.argsort(-shap_row):
        if shap_row[i] <= MIN_SHAP:
            return None
        feature = features[i]
        if feature in EXCLUDED_FEATURES:
            continue
        if FEATURE_INFO[feature]["kind"] == "flag" and flags.get(feature, 0) != 1:
            continue
        return feature
    return None


def review_stats(y, proba, is_thin, top1: list[str | None], proba_traditional,
                 threshold: float = DECISION_THRESHOLD, near_band: float = NEAR_THRESHOLD_BAND) -> dict:
    """05 심사 통계. 모든 배열은 같은 고객 순서. top1은 거절된 고객만 값이 있고 승인 고객은 None."""
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    thin = np.asarray(is_thin).astype(bool)
    proba_trad = np.asarray(proba_traditional, dtype=float)
    n = len(y)
    approved = proba < threshold
    rejected = ~approved

    def share(mask) -> float:
        return float(np.mean(mask)) if len(mask) else 0.0

    def default_rate(mask) -> float | None:
        return float(y[mask].mean()) if mask.any() else None

    scores = np.round((1 - proba) * CREDIT_SCORE_MAX).astype(int)
    grades = np.array([grade_of(s) for s in scores])
    near = np.abs(proba - threshold) <= near_band

    reasons = pd.Series([r for r, rej in zip(top1, rejected) if rej], dtype=object).fillna(OTHER)
    counts = reasons.value_counts()
    top = [f for f in counts.index if f != OTHER][:TOP_REASONS]
    top_rows = [{"feature": f, "feature_name_kr": label(f), "count": int(counts[f]),
                 "share": float(counts[f] / max(len(reasons), 1))} for f in top]
    other_count = int(len(reasons) - sum(r["count"] for r in top_rows))
    if other_count:
        top_rows.append({"feature": OTHER, "feature_name_kr": "기타", "count": other_count,
                         "share": float(other_count / len(reasons))})

    trad_approved = proba_trad < threshold
    return {
        "n": int(n),
        "threshold": float(threshold),
        "approval_rate": share(approved),
        "approved_count": int(approved.sum()),
        "rejected_count": int(rejected.sum()),
        "rejection_rate": share(rejected),
        "thin_filer_count": int(thin.sum()),
        "thin_filer_ratio": share(thin),
        "thin_filer_approval_rate": share(approved[thin]),
        "normal_approval_rate": share(approved[~thin]),
        "near_threshold": {"band": float(near_band), "count": int(near.sum()), "ratio": share(near)},
        "grades": [
            {"grade": g, "thin_filer": int((grades[thin] == g).sum()), "normal": int((grades[~thin] == g).sum()),
             "total": int((grades == g).sum())}
            for g, _, _ in RISK_GRADES
        ],
        "top1_reasons": top_rows,
        "overall_default_rate": float(y.mean()) if n else None,
        "approved_default_rate": {
            "all": default_rate(approved),
            "thin_filer": default_rate(approved & thin),
            "normal": default_rate(approved & ~thin),
        },
        "alt_data_effect": {   # 씬파일러만. 전통 변수만 쓴 모델 -> 최종 모델(대안 데이터 포함)
            "thin_filer_count": int(thin.sum()),
            "traditional_approval_rate": share(trad_approved[thin]),
            "final_approval_rate": share(approved[thin]),
            "traditional_approved_default_rate": default_rate(trad_approved & thin),
            "final_approved_default_rate": default_rate(approved & thin),
        },
    }


def shap_importance(shap_values: np.ndarray, X: np.ndarray, features: list[str]) -> dict:
    """04 전체 항목별 영향도. 평균 |SHAP| 내림차순 변수 목록과 전통/대안 비중."""
    shap_values = np.asarray(shap_values, dtype=float)
    X = np.asarray(X, dtype=float)
    mean_abs = np.abs(shap_values).mean(axis=0)
    total = mean_abs.sum() or 1.0
    rows = []
    for i in np.argsort(-mean_abs):
        x, s = X[:, i], shap_values[:, i]
        if np.std(x) > 0 and np.std(s) > 0:
            corr = np.corrcoef(x, s)[0, 1]
            direction = "up" if corr > 0 else "down"   # 값이 클수록 부도 위험 ↑ / ↓
        else:
            direction = None                           # 값이 한 가지뿐이라 방향을 알 수 없음
        rows.append({
            "feature": features[i],
            "feature_name_kr": label(features[i]),
            "group": "alternative" if features[i] in ALT_COLS else "traditional",
            "mean_abs_shap": float(mean_abs[i]),
            "share": float(mean_abs[i] / total),
            "direction": direction,
        })
    group_share = {g: float(sum(r["share"] for r in rows if r["group"] == g)) for g in ["alternative", "traditional"]}
    return {"importance": rows, "group_share": group_share}


# ---------------------------------------------------------------------------
# 실행 (데이터 필요)
# ---------------------------------------------------------------------------
def export_dashboard(save: bool = True) -> tuple[dict, dict]:
    import shap

    from src.data.pipeline import load_processed_splits
    from src.explainer.shap_explainer import compute_shap, load_model
    from src.models.estimators import build_final_model, load_best_params
    from src.models.export_metrics import N_JOBS

    splits = load_processed_splits()
    train, test = splits["train"], splits["test"]
    features = FEATURE_GROUPS["combined"]
    flag_cols = [f for f in features if FEATURE_INFO[f]["kind"] == "flag"]

    model = load_model()
    proba = model.predict_proba(test[features])[:, 1]
    rejected = proba >= DECISION_THRESHOLD

    # 거절 고객의 SHAP -> 거절 사유 1순위
    top1: list[str | None] = [None] * len(test)
    rejected_idx = np.flatnonzero(rejected)
    shap_rejected = compute_shap(test.iloc[rejected_idx][features]).values
    flags = test[flag_cols].to_dict("records")
    for row_shap, i in zip(shap_rejected, rejected_idx):
        top1[i] = top_reason(row_shap, flags[i], features)

    # 전통 변수만 쓴 모델 (export_metrics.thin_filer_uplift와 같은 방법)
    best = load_best_params()["xgboost"]
    scale_pos = (train[TARGET] == 0).sum() / (train[TARGET] == 1).sum()
    traditional_cols = FEATURE_GROUPS["traditional"]
    traditional = build_final_model("xgboost", best["imbalance_method"], best["params"], scale_pos).set_params(n_jobs=N_JOBS)
    traditional.fit(train[traditional_cols], train[TARGET])
    proba_trad = traditional.predict_proba(test[traditional_cols])[:, 1]

    stats = review_stats(test[TARGET], proba, test["is_thin_filer"] == 1, top1, proba_trad)
    stats |= {"description": "Test 고객을 신청 고객으로 보고 최종 모델로 심사한 결과 (대시보드 심사 통계용)",
              "created_at": datetime.now().isoformat(timespec="seconds"), "model": MODEL_VERSION}

    # 평균 |SHAP| (notebooks/08_shap_global.py와 같은 샘플)
    sample = test[features].sample(SHAP_SAMPLE, random_state=RANDOM_STATE)
    explanation = compute_shap(sample)
    importance = shap_importance(explanation.values, sample.to_numpy(), features)
    dependence = []
    for rank, row in enumerate(importance["importance"][:2], start=1):
        i = features.index(row["feature"])
        color = features[shap.utils.approximate_interactions(i, explanation.values, sample)[0]]   # dependence_plot의 색 변수
        dependence.append({"rank": rank, "feature": row["feature"], "feature_name_kr": row["feature_name_kr"],
                           "color_feature": color, "color_feature_kr": label(color)})
    global_shap = {"description": "변수별 평균 |SHAP| (대시보드 전체 항목별 영향도용)",
                   "created_at": datetime.now().isoformat(timespec="seconds"), "model": MODEL_VERSION,
                   "sample_size": SHAP_SAMPLE, **importance, "dependence": dependence}

    if save:
        REVIEW_STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        SHAP_GLOBAL_PATH.write_text(json.dumps(global_shap, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats, global_shap


if __name__ == "__main__":
    stats, global_shap = export_dashboard()
    print("저장:", REVIEW_STATS_PATH, SHAP_GLOBAL_PATH)
    print(f"승인율 {stats['approval_rate']:.1%} · 씬파일러 승인율 {stats['thin_filer_approval_rate']:.1%} · "
          f"기준 근처 {stats['near_threshold']['count']:,}명")
    print("평균 |SHAP| 상위 5:", [(r["feature_name_kr"], round(r["share"] * 100, 1)) for r in global_shap["importance"][:5]])
    print("의존도 그림:", [(d["feature_name_kr"], d["color_feature_kr"]) for d in global_shap["dependence"]],
          "(docs/ 그림이 이 순서와 다르면 notebooks/08_shap_global.py를 다시 실행하세요)")
