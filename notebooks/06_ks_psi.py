from src.config import FEATURE_GROUPS, TARGET
from src.data.pipeline import load_processed_splits
from src.explainer.shap_explainer import load_model
from sklearn.metrics import roc_auc_score
from src.models.metrics import calculate_psi, ks_statistic

splits = load_processed_splits()
train, test = splits['train'], splits['test']
y_train, y_test = train[TARGET], test[TARGET]
features = FEATURE_GROUPS['combined']

# 다시 학습하지 않고 최종 모델(Reweighting 완화 모델, src/config.py FINAL_MODEL_PATH)을 불러온다
# (MLflow Registry credit_risk_model@production과 같은 모델)
model = load_model()
pred_train = model.predict_proba(train[features])[:, 1]
pred_test = model.predict_proba(test[features])[:, 1]

# MLflow 최종 모델 run(xgboost_reweighted_v1.0) 기록값(Test AUC 0.8545, KS 0.5476, PSI 0.0007)과 맞는지 교차검증용
print(f'AUC (test): {roc_auc_score(y_test, pred_test):.4f}')

# ── KS Statistic ──
# 계산 함수는 src/models/metrics.py 한 곳에 두고 train.py(MLflow 기록)와 같이 쓴다.
ks, ks_thr = ks_statistic(y_test, pred_test)
print(f'KS Statistic (test): {ks:.4f}  (threshold={ks_thr:.4f})  -> 목표(0.28) {"달성" if ks >= 0.28 else "미달"}')

# ── PSI (Population Stability Index) ──
psi = calculate_psi(pred_train, pred_test)
print(f'PSI (train vs test 예측분포): {psi:.4f}  -> 목표(<0.1) {"달성" if psi < 0.1 else "미달"}')


'''
[배경]
KS Statistic: threshold를 0~1까지 움직이며 TPR-FPR 차이가 최대가 되는 지점을 찾아,
위험고객/정상고객이 가장 확실하게 갈리는 지점의 분리력을 측정 (신용평가 업계 표준 지표)
PSI: train과 test에서 나온 예측 점수(확률) 분포가 얼마나 비슷한지 비교.
10개 구간으로 나눠 각 구간 비율 차이를 로그 가중해 합산 (분포 안정성 검증용, 성능 지표 아님)

[결과] (2026-11-30, PR #9 반영 데이터 / 최종 모델 models/xgboost_reweighted_v1.0.joblib 로드, Test 22,500건)
AUC (test): 0.8545
KS Statistic (test): 0.5476 (threshold=0.4772) -> 목표(0.28) 달성
PSI (train vs test 예측분포): 0.0007 -> 목표(<0.1) 달성
MLflow 최종 모델 run(xgboost_reweighted_v1.0) 기록값(test_auc 0.8545, test_ks 0.5476, psi_train_test 0.0007)과 일치
-> 저장 모델과 기록이 같은 모델임을 확인
완화 전 모델(models/xgboost_v1.0.joblib, 2026-11-16)과 비교: AUC 0.8637 -> 0.8545, KS 0.5776 -> 0.5476, PSI 0.0003 -> 0.0007
(완화 전 모델의 PR #9 전후 비교: AUC 0.8640 -> 0.8637, KS 0.5745 -> 0.5776로 거의 같았음)

[원인] 옛 결과(KS 0.6505, AUC 0.9118)와 달라진 이유 (완화 전 모델 기준)
- 변화: KS 0.6505 -> 0.5776 (-0.0729), AUC 0.9118 -> 0.8637 (-0.0481)
- PR #4 전 시뮬레이터는 대안 변수 값을 타겟(부도 여부)으로 직접 낮춰 만들어서, 대안데이터에 정답 정보가 섞여 있었음(타겟 누수)
- 지금은 전통 변수로 만든 신용점수 + 노이즈로 대안 변수를 만들기 때문에 누수가 없음 -> 옛 수치는 부풀려진 값이라 폐기
- 이전 노트북은 하이퍼파라미터를 코드에 직접 적고 다시 학습했음 -> 최종 모델 파일을 불러오도록 바꿔 MLflow 기록과 숫자를 맞춤

[해석]
- KS 0.5476: threshold=0.4772 지점에서 부도/정상 고객의 누적분포 차이가 0.55로 최대.
  목표 0.28의 약 2배이고, 흔히 쓰는 우수 기준(0.4)도 넘음. 누수를 빼고 공정성 완화를 한 뒤에도 분리력은 충분함
- PSI 0.0007: train/test 예측 분포가 사실상 같음 (같은 원천에서 층화 분할했으니 당연한 결과)
  -> 실제 운영 데이터가 들어왔을 때의 드리프트 감지 용도는 아직 검증 안 됨 (보너스 CSI 과제와 연결)

[결론]
KS·PSI 모두 목표 충족. 최종 모델(XGBoost, scale_pos_weight + Reweighting, combined)의 분리력과 안정성 확인.
리포트에는 옛 수치(0.6505)를 쓰지 말고, 최종 모델 수치(0.5476)를 쓸 것 (완화 전 모델은 0.5776).

[최종 모델 성능 스펙 종합] (MLflow 최종 모델 run + 05 노트북)
AUC 0.8545 | KS 0.5476 | PSI 0.0007 | 씬파일러 AUC uplift +0.0401 (95% CI +0.029 ~ +0.052, 점추정으로 목표 달성)
'''
