import numpy as np
import pandas as pd
from src.config import FEATURE_GROUPS, PROJECT_ROOT
from src.data.pipeline import load_processed_splits, load_raw_splits
from src.explainer.features import label
from src.explainer.shap_explainer import compute_shap, save_global_plots, to_display_values, top_features_idx

features = FEATURE_GROUPS['combined']
test = load_processed_splits()['test']

# 전체 test(22,500건)도 계산은 되지만 그림이 점으로 뒤덮여 읽기 어려움 -> 1,000건 샘플 (seed 42)
X_sample = test[features].sample(1000, random_state=42)
explanation = compute_shap(X_sample)

# 검증: base_value + SHAP 합 = 모델 출력(log-odds)인지 (TreeExplainer는 근사가 없어서 거의 0이어야 함)
from src.explainer.shap_explainer import load_model
margin = load_model().predict(X_sample, output_margin=True)
gap = np.abs(explanation.base_values + explanation.values.sum(axis=1) - margin).max()
print(f'base_value={explanation.base_values[0]:.4f}  |SHAP 합 + base - 모델 출력| 최대 = {gap:.2e}')

# 그림의 x축(Dependence)은 원래 값으로 (같은 고객 번호의 전처리 전 값, 모델 입력 아님)
X_display = to_display_values(load_raw_splits()['test'].loc[X_sample.index])
saved = save_global_plots(explanation, X_sample, PROJECT_ROOT / 'docs', X_display=X_display)
for name, path in saved.items():
    print(f'저장: {path.relative_to(PROJECT_ROOT).as_posix()}')

# 중요도 표 (평균 |SHAP|, 그리고 SHAP과 피처 값의 방향)
order = top_features_idx(explanation)
mean_abs = np.abs(explanation.values).mean(axis=0)
table = pd.DataFrame({
    '변수': [features[i] for i in order],
    '한글': [label(features[i]) for i in order],
    '평균|SHAP|': mean_abs[order].astype(float).round(4),
    '비중(%)': (mean_abs[order].astype(float) / mean_abs.sum() * 100).round(1),
    # 값이 클수록 부도 위험이 커지면 +, 작아지면 - (피처 값과 SHAP 값의 상관)
    '방향': [np.sign(np.corrcoef(X_sample.iloc[:, i], explanation.values[:, i])[0, 1])
             if X_sample.iloc[:, i].std() > 0 else 0 for i in order],
})
pd.set_option('display.width', 200)
print(table.to_string(index=False))

group_share = {
    g: mean_abs[[features.index(c) for c in FEATURE_GROUPS[g]]].sum() / mean_abs.sum()
    for g in ['traditional', 'alternative']
}
print(f"\n중요도 비중: 전통 {group_share['traditional']:.1%} / 대안 {group_share['alternative']:.1%}")

'''
[배경]
최종 모델(XGBoost, scale_pos_weight + Reweighting, combined 22개)이 무엇을 보고 부도를 판단하는지 전역으로 확인.
SHAP 값 = 변수 하나가 그 고객의 예측을 평균(base value)에서 얼마나 밀어냈는지. 단위는 log-odds(부도 확률의 로짓),
양수 = 부도 위험을 올림. 모든 변수의 SHAP 합 + base value = 그 고객의 모델 출력.
TreeExplainer는 트리를 직접 따라가 계산하므로 근사가 없음 -> 아래 검증에서 합이 모델 출력과 일치하는지 확인.

[결과] (2026-11-30, PR #9 반영 데이터, 최종 모델 models/xgboost_reweighted_v1.0.joblib, Test에서 1,000건 샘플 seed 42)
base_value=0.0221  |SHAP 합 + base - 모델 출력| 최대 = 2.38e-06 -> 계산 정확 (float32 반올림 수준)

순위  변수                         평균|SHAP|  비중    방향(값이 클수록)
1     금융앱 월 접속 횟수 (대안)     0.4223    18.8%   위험 ↓
2     통신비 정상납부율 (대안)       0.2626    11.7%   위험 ↓
3     공과금 정상납부율 (대안)       0.2505    11.2%   위험 ↓
4     정기 결제 건수 (대안)          0.1853     8.3%   위험 ↓
5     나이                           0.1778     7.9%   위험 ↑
6     신용한도 사용률                0.1441     6.4%   위험 ↑
7     30~59일 연체 횟수              0.1273     5.7%   위험 ↑
8     90일 이상 연체 횟수            0.1073     4.8%   위험 ↑
9     보유 대출·신용한도 수          0.1015     4.5%   위험 ↑
10    부동산 담보대출 수             0.0849     3.8%   위험 ↑
11    소비 일관성 점수 (대안)        0.0785     3.5%   위험 ↓
...   (12~22위는 각 3.2% 이하, 씬파일러 표시를 뺀 표시 컬럼 5개는 합쳐 0.6% 미만)
중요도 비중: 전통 46.6% / 대안 53.4%

그림 (docs/): shap_summary.png(상위 15개), shap_importance_bar.png, shap_dependence_top1.png(금융앱 월 접속 횟수),
shap_dependence_top2.png(통신비 정상납부율). Dependence의 x축은 원래 값.

완화 전 모델(models/xgboost_v1.0.joblib, 2026-11-16) 대비
- 1~5위: 공과금(16.6%), 통신비(14.6%), 정기 결제(10.7%), 신용한도 사용률(8.0%), 금융앱 접속(7.2%)
  -> 금융앱 접속(5위 -> 1위), 통신비, 공과금, 정기 결제, 나이 순으로 바뀜
- 나이: 8위(4.9%, 나이가 많을수록 위험 ↓) -> 5위(7.9%, 나이가 많을수록 위험 ↑). 방향이 반대로 바뀜
- 중요도 비중은 거의 같음 (전통 46.5% / 대안 53.5% -> 46.6% / 53.4%)

[해석]
- 방향: 납부율·정기결제·앱 접속이 많을수록 위험 ↓ / 한도 사용률·연체 횟수가 많을수록 위험 ↑로 상식과 맞음.
  나이만 완화 전과 반대로 "나이가 많을수록 위험 ↑"가 됨. Reweighting은 나이를 덜 쓰는 방식이 아니라,
  나이를 반대 방향으로 써서 나이에 얽힌 다른 변수의 영향을 상쇄하는 방식으로 집단 지표를 맞춤 (10_fairness.py [해석] 5)
- 금융앱 월 접속 횟수가 1위로 올라감. 대안 변수 중 나이 정보가 거의 없는 변수라서(나이와 상관 0.07, 나머지 4개는 0.40~0.47)
  Reweighting으로 나이와 부도의 관계를 지운 뒤 가장 많이 쓰임. 나머지 4개는 나이가 많을수록 값이 좋아서, 그 몫을 나이가
  반대 방향으로 상쇄함 (20-34와 55+의 예측 차이 중 나이의 몫 +0.26 -> -0.42, 금융앱 접속 횟수의 몫 -0.08 -> -0.21).
  Dependence(top1)에서 접속이 많은 구간(13회 이상)은 접속 횟수가 같아도 나이가 많을수록 SHAP이 높게(위험을 덜 낮추게) 찍힘
- 연체 횟수는 평균 순위는 7~8위지만, Summary에서 연체가 있는 소수 고객은 SHAP +0.3 ~ +1.4로 가장 크게 튐
  -> "드물지만 한 번 있으면 결정적인" 변수. 평균 |SHAP|만 보면 과소평가됨.
- 금융앱 월 접속 횟수 Dependence: 13회 정도까지는 접속이 많을수록 위험이 계단처럼 내려가고, 그 뒤로는 거의 평평함.
  통신비 정상납부율 Dependence: 납부율이 높을수록 위험이 내려가고, 1.0(완납)에 가까워지면 크게 내려감.
  트리 모델이라 연속적인 곡선이 아니라 구간별 계단 모양.

[원인] 대안 변수가 상위 4개를 차지하는데, 05에서는 일반 고객에게 대안데이터 효과가 없었던(-0.007) 이유
- 대안 변수는 시뮬레이터가 "전통 변수로 만든 신용점수 + 노이즈"로 생성함 (PR #4, README 참고)
  -> 대안 변수 안에 전통 변수의 정보가 이미 압축돼 들어 있음.
- SHAP은 서로 상관된 변수끼리 공을 나눠 가짐. 같은 정보를 전통·대안이 둘 다 갖고 있으면,
  모델이 어느 쪽으로 쪼개 썼는지에 따라 대안 변수 쪽 SHAP이 커질 수 있음.
- 그래서 "SHAP 중요도가 높다" ≠ "그 변수가 새 정보를 더한다". 새 정보의 크기는 05의 uplift(추가했을 때 AUC 증가)로 봐야 함.

[결론]
1. 모델 판단 근거의 방향은 금융 상식과 일치하고, SHAP 계산도 정확함 (합 검증 오차 3e-6).
2. 리포트에서 "대안데이터가 가장 중요한 변수"라고 쓰면 과장. 대안 변수는 시뮬레이션상 전통 정보를 담고 있어
   SHAP 중요도가 부풀려질 수 있음 -> "중요도(SHAP)"와 "추가 효과(uplift)"를 구분해서 서술.
3. 나이가 5위(7.9%)로 완화 전 모델(8위, 4.9%)보다 커지고 방향도 반대가 됨 (나이가 많을수록 위험 ↑).
   연령대별 결과는 10_fairness.py에서 확인: 완화 전 연령대 DI 0.69, TPR·FPR 차이 0.30·0.31로 기준 밖 ->
   최종 모델(완화 모델)은 DI 0.90, 차이 0.06·0.02로 기준 안. 나이는 거절 사유에서는 뺀다 (src/explainer/reasons.py)

[리포트 활용]
"SHAP 중요도 vs uplift" 대비는 논문의 한계/논의 절에 그대로 쓸 수 있음 (상관된 피처에서 SHAP 해석의 주의점).
'''
