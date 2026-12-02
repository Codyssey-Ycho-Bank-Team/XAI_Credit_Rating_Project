"""Bias Mitigation: Reweighting (Kamiran & Calders, 2012). API(/fairness, /fairness/mitigation)는 load_fairness_results()로 저장된 결과를 읽는다.
완화 후 모델이 실제 심사에 쓰는 최종 모델이다 (src/config.py FINAL_MODEL_PATH, Registry credit_risk_model@production).

흐름:
  ① 완화 전 모델(ANOVA로 고른 알고리즘을 가중치 없이 학습한 모델, models/{알고리즘}_v1.0.joblib)로 완화 전 지표를 계산한다
  ② Train에서 보호 속성(MITIGATION_ATTRIBUTE) × 정답 조합마다 가중치를 계산해, 같은 설정(best_params.json)으로 다시 학습한다 (완화 후 모델)
  ③ 두 모델을 같은 threshold(train.py DECISION_THRESHOLD)로 Test에서 비교한다: 성능 + 보호 속성별 DI Ratio, Equalized Odds
  ④ models/fairness_results_v1.0.json에 저장하고, 완화 후 모델은 models/{알고리즘}_reweighted_v1.0.joblib로 저장한다
  ⑤ 완화 후 모델을 MLflow에 기록하고 Model Registry에 최종 모델로 등록한다 (alias production + 태그 stage: Production)

완화 후 모델을 최종 모델로 쓰는 이유 (2026-11-28 결정, 근거: notebooks/10_fairness.py):
  완화 전 모델은 연령대 DI 0.69, TPR·FPR 차이 0.30·0.31로 공정성 기준 밖이다 (20-34 승인율 55%, 55+ 89%).
  완화 후 모델은 세 기준을 모두 충족하고, AUC·KS도 과제 목표(0.78, 0.28)를 넘는다.
  대가: Test AUC 0.8637 -> 0.8545, 승인 고객 부도율 1.98% -> 2.22%

Reweighting 가중치: w(집단 a, 정답 y) = P(a) × P(y) ÷ P(a, y)
  가중치를 주면 학습 데이터에서 집단과 정답이 서로 독립이 된다 (모든 집단의 부도율이 전체 부도율과 같아진다).
  예측 때는 집단 정보가 필요 없고, 모든 고객에게 같은 threshold를 쓴다.

실행 (프로젝트 루트에서, data/processed와 models/의 모델·best_params.json·anova_results가 있어야 한다):
  docker-compose up -d mlflow                 # ⑤ Registry 등록에 MLflow 서버가 필요하다
  python -X utf8 -m src.fairness.mitigation
"""

import json
import logging
from datetime import datetime
from functools import lru_cache
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator
from sklearn.metrics import roc_auc_score

from src.config import (
    DI_RANGE, EO_MAX_DIFF, FAIRNESS_RESULTS_PATH, FEATURE_COLS, MITIGATION_ATTRIBUTE, MODEL_DIR, PREPROCESSOR_PATH,
    PROCESSED_DIR, PROTECTED_GROUPS, TARGET,
)
from src.fairness.metrics import fairness_report
from src.models.estimators import build_final_model, load_best_params
from src.models.metrics import calculate_psi, classification_metrics, ks_statistic
from src.models.tracking import log_data_settings, log_model, register_final_model, start_experiment, start_run
from src.models.train import DECISION_THRESHOLD, FEATURE_GROUP, MODEL_VERSION
from src.statistics.anova import cv_fold_aucs, load_anova_results


def run_mitigation(save: bool = True) -> dict[str, Any]:
    """완화 전/후 모델을 Test에서 비교한다. save가 True면 결과 JSON과 완화 후 모델 파일을 저장하고,
    완화 후 모델을 MLflow에 기록해 Model Registry의 최종 모델로 등록한다 (MLflow 서버가 켜져 있어야 한다)."""
    from src.data.pipeline import load_processed_splits   # 데이터가 있어야 하는 작업이라 여기서만 불러온다

    splits = load_processed_splits()
    algorithm = load_anova_results()["selected_algorithm"]
    before_model = joblib.load(MODEL_DIR / f"{algorithm}_{MODEL_VERSION}.joblib")
    after_model = train_reweighted(splits["train"], algorithm)
    train = splits["train"]

    results = {
        "description": "완화 전(가중치 없이 학습한 모델) / 후(Reweighting으로 다시 학습한 모델 = 최종 모델)의 성능과 보호 속성별 공정성 지표 (Test)",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data": _data_settings(),
        "split": "test",
        "threshold": DECISION_THRESHOLD,
        "criteria": {"di_range": list(DI_RANGE), "eo_max_diff": EO_MAX_DIFF},
        "mitigation": {
            "method": "reweighting",
            "attribute": MITIGATION_ATTRIBUTE,
            "weights": _weight_table(train[TARGET], train[MITIGATION_ATTRIBUTE]),
        },
        "before": {"model": f"{algorithm}_{MODEL_VERSION}", **evaluate(before_model, splits["test"])},
        "after": {"model": f"{algorithm}_reweighted_{MODEL_VERSION}", **evaluate(after_model, splits["test"])},
    }
    if save:
        joblib.dump(after_model, MODEL_DIR / f"{algorithm}_reweighted_{MODEL_VERSION}.joblib")
        FAIRNESS_RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        load_fairness_results.cache_clear()
        register_mitigated_model(after_model, algorithm, splits, results)
    return results


def register_mitigated_model(
    model: BaseEstimator, algorithm: str, splits: dict[str, pd.DataFrame], results: dict[str, Any],
) -> str:
    """완화 후 모델을 MLflow에 final run으로 기록하고 Model Registry에 최종 모델로 등록한다. run_id를 돌려준다.
    train.py의 final run과 같은 항목(params, CV·Test 지표, PSI, 모델·전처리기 파일)에 완화 설정과 공정성 지표를 더한다.
    예전 최종 모델 버전의 태그는 register_final_model()이 stage: Archived로 바꾼다."""
    train, test = splits["train"], splits["test"]
    X_train, X_test, y_test = train[FEATURE_COLS], test[FEATURE_COLS], test[TARGET]
    best_params = load_best_params()
    imbalance_method = best_params[algorithm]["imbalance_method"]
    weights = reweighting_weights(train[TARGET], train[MITIGATION_ATTRIBUTE])
    cv_scores = cv_fold_aucs(algorithm, FEATURE_GROUP, splits, best_params, sample_weight=weights)   # ANOVA와 같은 fold AUC
    proba_train, proba_test = model.predict_proba(X_train)[:, 1], model.predict_proba(X_test)[:, 1]
    after = results["after"]

    start_experiment(algorithm)
    with start_run(run_name=after["model"]) as run:
        mlflow.set_tags({
            "run_type": "final", "imbalance_method": imbalance_method, "feature_group": FEATURE_GROUP,
            "mitigation": "reweighting",
        })
        log_data_settings()   # 어떤 시뮬레이션 설정(씬파일러 비율, 편향 등)의 데이터로 학습했는지
        mlflow.log_params(model.get_params())
        mlflow.log_params({
            "model_name": algorithm,
            "model_version": MODEL_VERSION,
            "imbalance_method": imbalance_method,
            "feature_group": FEATURE_GROUP,
            "n_features": X_train.shape[1],
            "cv_folds": len(cv_scores),
            "decision_threshold": DECISION_THRESHOLD,
            "preprocessor": PREPROCESSOR_PATH.name,
            "mitigation_method": "reweighting",
            "mitigation_attribute": MITIGATION_ATTRIBUTE,
            "mitigation_weights": json.dumps(results["mitigation"]["weights"], ensure_ascii=False),
        })
        for fold, score in enumerate(cv_scores):
            mlflow.log_metric("cv_auc", score, step=fold)   # fold별 점수 (UI에서 그래프로 보임)
        mlflow.log_metrics({
            "cv_auc_mean": float(np.mean(cv_scores)),
            "cv_auc_std": float(np.std(cv_scores)),
            **{f"test_{k}": float(v) for k, v in classification_metrics(y_test, proba_test, DECISION_THRESHOLD).items()},
            "psi_train_test": float(calculate_psi(proba_train, proba_test)),
            "test_approval_rate": after["performance"]["approval_rate"],
            "test_approved_default_rate": after["performance"]["approved_default_rate"],
            **{
                f"test_{attribute}_{key}": after[attribute][key]
                for attribute in PROTECTED_GROUPS
                for key in ("di_ratio", "equalized_odds_tpr_diff", "equalized_odds_fpr_diff")
            },
        })
        # input_example을 실수형으로 바꾸는 이유는 train.py와 같다 (표시 컬럼이 정수형이라 입력 형식이 정수로 고정되는 문제)
        log_model(model, input_example=X_train.head(3).astype("float64"))
        mlflow.log_artifact(str(PREPROCESSOR_PATH), "preprocessor")   # API에 필요한 모델 + 전처리기 한 쌍
        mlflow.log_artifact(str(FAIRNESS_RESULTS_PATH), "fairness")   # 완화 전/후 비교 결과
        run_id = run.info.run_id
    register_final_model(run_id)
    return run_id


def reweighting_weights(y: pd.Series, groups: pd.Series) -> pd.Series:
    """고객마다 Reweighting 가중치 w(집단, 정답) = P(집단) × P(정답) ÷ P(집단, 정답)를 돌려준다."""
    table = _weights_by_cell(y, groups)
    return pd.Series([table[(group, label)] for group, label in zip(groups, y)], index=y.index)


def train_reweighted(train: pd.DataFrame, algorithm: str, features: list[str] = FEATURE_COLS,
                     n_jobs: int | None = None) -> BaseEstimator:
    """완화 전 모델과 같은 설정(best_params.json)으로, Reweighting 가중치를 주고 Train 전체로 다시 학습한다 (최종 모델).

    features: 기본은 통합 22개(최종 모델). 전통 17개를 주면 씬파일러 비교용 전통 모델을 같은 방법으로 학습한다
              (notebooks/05, src/models/export_metrics.py, src/models/export_dashboard.py).
    n_jobs: 스레드 수. 스레드 수가 바뀌면 AUC 넷째 자리가 달라져서, 05 노트북과 같은 값을 내야 할 때 고정한다.
    """
    X, y = train[features], train[TARGET]
    best = load_best_params()[algorithm]
    scale_pos_weight = float((y == 0).sum() / (y == 1).sum())
    model = build_final_model(algorithm, best["imbalance_method"], best["params"], scale_pos_weight)
    if isinstance(model, Pipeline):   # SMOTE가 데이터를 새로 만들면 고객별 가중치와 줄이 맞지 않는다
        raise ValueError("SMOTE를 쓰는 모델에는 Reweighting 가중치를 그대로 넣을 수 없습니다.")
    if n_jobs is not None:
        model.set_params(n_jobs=n_jobs)
    weights = reweighting_weights(y, train[MITIGATION_ATTRIBUTE])
    return model.fit(X, y, sample_weight=weights.to_numpy())


def evaluate(model: BaseEstimator, part: pd.DataFrame, threshold: float = DECISION_THRESHOLD) -> dict[str, Any]:
    """모델 하나의 성능과 보호 속성별 공정성 지표. 부도 확률이 threshold 미만이면 승인한다."""
    proba = model.predict_proba(part[FEATURE_COLS])[:, 1]
    approved = proba < threshold
    y = part[TARGET]
    result = {
        "performance": {
            "auc": float(roc_auc_score(y, proba)),
            "ks": float(ks_statistic(y, proba)[0]),
            "approval_rate": float(approved.mean()),
            "approved_default_rate": float(y[approved].mean()),   # 승인한 고객 중 실제 부도 비율 (완화의 비용)
        },
    }
    for attribute, protected in PROTECTED_GROUPS.items():
        result[attribute] = fairness_report(y, approved, part[attribute], protected, attribute)
    return result


@lru_cache(maxsize=1)
def load_fairness_results() -> dict[str, Any]:
    """저장된 공정성 결과를 읽는다 (데이터 파일 불필요).
    API /fairness는 최종 모델인 "after"를, /fairness/mitigation은 "before"와 "after"를 쓴다."""
    if not FAIRNESS_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"{FAIRNESS_RESULTS_PATH.name} 파일이 없습니다. 먼저 `python -X utf8 -m src.fairness.mitigation`을 실행하세요."
        )
    return json.loads(FAIRNESS_RESULTS_PATH.read_text(encoding="utf-8"))


def _weights_by_cell(y: pd.Series, groups: pd.Series) -> dict[tuple[str, int], float]:
    """{(집단, 정답): 가중치}. P(집단) × P(정답) ÷ P(집단, 정답)."""
    p_group = groups.value_counts(normalize=True)
    p_label = y.value_counts(normalize=True)
    p_joint = pd.crosstab(groups, y, normalize=True)
    return {
        (group, label): float(p_group[group] * p_label[label] / p_joint.loc[group, label])
        for group in p_joint.index for label in p_joint.columns
    }


def _weight_table(y: pd.Series, groups: pd.Series) -> dict[str, dict[str, float]]:
    """JSON 저장용 가중치 표 {집단: {"정상(0)": 가중치, "부도(1)": 가중치}}."""
    table = _weights_by_cell(y, groups)
    return {
        str(group): {"정상(0)": round(table[(group, 0)], 4), "부도(1)": round(table[(group, 1)], 4)}
        for group in sorted({group for group, _ in table})
    }


def _data_settings() -> dict[str, Any]:
    """어떤 데이터로 계산했는지 남긴다 (data/processed/metadata.json의 설정과 만든 시각)."""
    path = PROCESSED_DIR / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _print_comparison(results: dict[str, Any]) -> None:
    """완화 전/후 비교를 콘솔에 표로 출력한다."""
    before, after = results["before"], results["after"]
    rows = {
        "AUC": ("performance", "auc"), "KS": ("performance", "ks"),
        "승인율": ("performance", "approval_rate"), "승인 고객 부도율": ("performance", "approved_default_rate"),
    }
    for attribute in PROTECTED_GROUPS:
        rows[f"[{attribute}] DI Ratio"] = (attribute, "di_ratio")
        rows[f"[{attribute}] TPR 차이"] = (attribute, "equalized_odds_tpr_diff")
        rows[f"[{attribute}] FPR 차이"] = (attribute, "equalized_odds_fpr_diff")
    table = pd.DataFrame(
        {name: [before[a][k], after[a][k]] for name, (a, k) in rows.items()}, index=["완화 전", "완화 후"],
    ).T
    print(f"========== 완화 전/후 비교 (Test, threshold {results['threshold']}) ==========")
    print(table.round(4).to_string())
    for attribute in PROTECTED_GROUPS:
        print(f"[{attribute}] 집단별 승인율 / TPR / FPR (완화 전 -> 후)")
        for group, metrics in before[attribute]["groups"].items():
            changed = after[attribute]["groups"][group]
            print(
                f"  {group:<6} 승인율 {metrics['approval_rate']:.3f} -> {changed['approval_rate']:.3f}  "
                f"TPR {metrics['tpr']:.3f} -> {changed['tpr']:.3f}  FPR {metrics['fpr']:.3f} -> {changed['fpr']:.3f}"
            )
    print("가중치:", results["mitigation"]["weights"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    _print_comparison(run_mitigation())
    print("저장:", FAIRNESS_RESULTS_PATH)
