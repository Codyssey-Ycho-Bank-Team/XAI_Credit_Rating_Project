import numpy as np
from src.config import FEATURE_COLS, PROJECT_ROOT
from src.data.pipeline import load_processed_splits, load_raw_splits
from src.explainer.reasons import INPUT_COLS, explain
from src.explainer.shap_explainer import compute_shap, load_model, save_waterfall, to_display_values

test, raw = load_processed_splits()['test'], load_raw_splits()['test']
X = test[FEATURE_COLS]
prob = load_model().predict_proba(X)[:, 1]

# 대표 사례 3명: 같은 기준으로 고르면 누가 돌려도 같은 고객이 나온다 (test 순서상 첫 번째)
cases = {
    'rejected_thin': X.index[(prob >= 0.5) & (test['is_thin_filer'] == 1)][0],    # 거절된 씬파일러
    'rejected_normal': X.index[(prob >= 0.9) & (test['is_thin_filer'] == 0)][0],  # 부도 확률이 매우 높은 일반 고객
    'approved': X.index[prob < 0.1][0],                                             # 승인된 고객
}

for name, idx in cases.items():
    customer = {col: (None if np.isnan(v) else float(v)) for col, v in raw.loc[idx, INPUT_COLS].items()}
    result = explain(customer)

    row = compute_shap(X.loc[[idx]])[0]
    path = save_waterfall(row, to_display_values(raw.loc[[idx]]).iloc[0].to_dict(),
                          PROJECT_ROOT / 'docs' / f'shap_waterfall_{name}.png')

    print(f"\n== {name} (고객 번호 {idx}, 연령대 {raw.loc[idx, 'age_group']}, 실제 부도 {int(raw.loc[idx, 'SeriousDlqin2yrs'])})")
    print(f"심사 결과: {result['approval_status']}  부도 확률 {result['default_probability']:.4f}  "
          f"위험 요인 {result['total_rejection_factors']}개")
    for reason in result['rejection_reasons']:
        print(f"  {reason['rank']}. {reason['explanation']}")
    print(f"그림: {path.relative_to(PROJECT_ROOT).as_posix()}")

'''
[배경]
전역 해석(08)은 "모델이 전반적으로 무엇을 보는가", 지역 해석은 "이 고객은 왜 이 결과인가".
대출 거절 시 사유를 고지해야 하므로(금융분야 AI 가이드라인), 고객 1명의 SHAP으로 거절 사유 Top 5 문장을 만든다.
- Waterfall: base value(평균 출력 0.022)에서 시작해 변수별 SHAP을 더해 최종 출력 f(x)에 도달하는 과정. 단위 log-odds.
- 거절 사유: src/explainer/reasons.py의 explain(). 부도 위험을 올린 변수(SHAP > 0)를 큰 순서로 5개,
  비교 기준은 Train에서 모델이 승인한 고객의 동일 연령대 중앙값 (models/reason_reference_v1.0.json).
  기여도는 과제 /explain 예시처럼 신용 관점 부호 (음수 = 불리).

[결과] (2026-11-30, PR #9 반영 데이터, 최종 모델(완화 모델), threshold 0.5, 사례는 test 순서상 조건을 만족하는 첫 고객)
1) 거절된 씬파일러 (고객 138398, 55+ 61세, 실제 정상) 부도 확률 0.5020, 위험 요인 4개 (나이를 사유에서 빼기 전에는 5개)
  1. 연체 기록 등 금융 거래 이력이 부족한 고객(씬파일러)입니다 (기여도: -0.12)
  2. 보유 대출·신용한도 수가 14개로, 동일 연령대 승인 고객 중앙값(8개) 대비 높습니다 (기여도: -0.11)
  3. 통신비 정상납부율이 74%로, 동일 연령대 승인 고객 중앙값(97%) 대비 낮습니다 (기여도: -0.10)
  4. 월소득이 $4,513으로, 동일 연령대 승인 고객 중앙값($5,800) 대비 낮습니다 (기여도: -0.03)
  사유에서 뺀 나이가 가장 큰 위험 요인 (SHAP +0.20, Waterfall에는 보임)
2) 거절된 일반 고객 (고객 78872, 55+ 58세, 실제 부도) 부도 확률 0.9681, 위험 요인 10개 (사유에서 뺀 나이 SHAP +0.22)
  1. 금융앱 월 접속 횟수가 4회로, 동일 연령대 승인 고객 중앙값(12회) 대비 낮습니다 (기여도: -0.89)
  2. 90일 이상 연체 횟수가 5회로, 동일 연령대 승인 고객 중앙값(0회) 대비 높습니다 (기여도: -0.82)
  3~5. 통신비 납부율 38%, 공과금 납부율 21%, 정기 결제 1건 (기여도 -0.50 ~ -0.32)
3) 승인된 고객 (고객 149026, 55+ 76세, 일반 고객, 실제 정상) 부도 확률 0.0386, 위험 요인 1개 (부양가족 수 -0.03으로 작음)
  통신비 납부율, 정기 결제 건수, 금융앱 접속 횟수가 위험을 크게 낮춤 (Waterfall에서 -0.71, -0.56, -0.53). 나이는 위험을 올림(+0.16)

그림 (docs/): shap_waterfall_rejected_thin.png, shap_waterfall_rejected_normal.png, shap_waterfall_approved.png

완화 전 모델(models/xgboost_v1.0.joblib, 2026-11-16)과의 차이: 모델이 바뀌어 부도 확률이 달라지므로 사례 1·3은 다른 고객이 뽑힘.
같은 고객인 사례 2는 1위 사유가 "90일 이상 연체 5회"(-0.86)에서 "금융앱 접속 4회"(-0.89)로 바뀜 (연체는 -0.82로 2위)

[해석]
- 사례 1은 부도 확률 0.502로 경계선에서 거절됨. 고객에게 알리는 사유 4개는 기여도가 작고(-0.12 ~ -0.03),
  가장 큰 위험 요인은 사유에서 뺀 나이(+0.20). 최종 모델은 55+에서 나이를 위험을 올리는 쪽으로 씀
  (10_fairness.py 결과 3: 나이를 사유 후보로 되돌리면 55+ 거절 고객의 88%가 Top 5에 나이를 받음)
  -> 나이를 사유에서 빼면, 나이가 결정적인 고객에게는 알리는 사유가 실제 판단 근거보다 약해 보일 수 있음.
- 사례 2(일반 고객)는 금융앱 접속(-0.89)과 90일 이상 연체(-0.82)가 비슷하게 큼. 사례 3은 대안 변수가 좋아서 승인됨.
- 주의할 점: Test에서 신용한도 사용률이 0%인 고객 1,643명 중 91%는 이 변수가 위험을 올림(SHAP 평균 +0.12).
  한도를 전혀 안 쓰는 사람은 신용 활동이 없다는 신호로 학습된 것으로 보이며,
  거절 사유 문장("동일 연령대 승인 고객 중앙값 대비 낮습니다")만 보면 고객이 이해하기 어려울 수 있음.

[결론]
1. 거절 사유 Top 5가 과제 형식(feature, current_value, shap_contribution, explanation + rank, feature_name_kr,
   reference_value)으로 자동 생성됨. API는 explain(고객 원래 값 dict)만 호출하면 됨 (데이터 파일 불필요).
2. 사유 문장은 원래 값(%, 회, 달러)으로 표시하고, 씬파일러의 결측 연체 기록은 "정보가 없습니다"로 표시.
3. 나이는 거절 사유에서 뺌 (2026-11-16 결정, src/explainer/reasons.py EXCLUDED_FEATURES).
   바꿀 수 없는 보호 속성이라 "나이 때문에 거절"이라고 알리면 연령 차별로 보일 수 있음.
   빼지 않았다면 Top 5 사유에 나이를 받는 Test 거절 고객: 완화 전 모델 27%(20-34는 54%), 최종 모델 33%(55+는 88%).
   shap_values와 Waterfall에는 남아 있어 심사역은 볼 수 있음. 다만 사례 1처럼 나이가 가장 큰 요인인 고객도 있음.
4. 남은 과제: "값이 낮을수록 위험"이 직관과 반대인 변수(신용한도 사용률 0% 등)의 문장 표현.

[리포트 활용]
사례 1은 "보호 속성을 사유에서 빼는 것"과 "모델이 보호 속성을 쓰지 않는 것"이 다르다는 점(10_fairness.py [해석] 5)의 예로 쓸 수 있음.
'''
