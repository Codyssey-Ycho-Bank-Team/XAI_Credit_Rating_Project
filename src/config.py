import os
from pathlib import Path

from dotenv import load_dotenv

# 프로젝트 루트
PROJECT_ROOT = Path(__file__).resolve().parent.parent   # 이 파일 기준 두 단계 위 폴더
load_dotenv(PROJECT_ROOT / ".env")                      # .env의 환경 변수(Kaggle API 키 등)를 불러온다

# 경로
DOWNLOAD_PATH = PROJECT_ROOT / "data" / "raw"               # Kaggle 원본 데이터 저장 폴더
DATA_SET_PATH = DOWNLOAD_PATH / "cs-training.csv"           # 사용하는 원본 데이터 파일
HOME_CREDIT_PATH = DOWNLOAD_PATH / "home_credit"            # Home Credit 원본 저장 폴더 (씬파일러 가중치 근거용)
HOME_CREDIT_APPLICATION_PATH = HOME_CREDIT_PATH / "application_train.csv"   # 고객 정보 (고객 1명 = 1행)
HOME_CREDIT_BUREAU_PATH = HOME_CREDIT_PATH / "bureau.csv"                   # CB 기록 (대출·카드 1건 = 1행)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"         # 파이프라인 결과(parquet, metadata.json) 저장 폴더
MODEL_DIR = PROJECT_ROOT / "models"                         # 학습된 모델 저장 폴더
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor_v1.0.joblib"  # 학습된 전처리기 저장 경로
FINAL_MODEL_PATH = MODEL_DIR / "xgboost_reweighted_v1.0.joblib"   # 실제 심사에 쓰는 최종 모델: Reweighting 완화 모델 (src/fairness/mitigation.py가 저장·Registry 등록)
FINAL_MODEL_NAME = FINAL_MODEL_PATH.stem                     # 최종 모델 이름 (API /health·/predict 응답, 결과 JSON의 model)
ANOVA_RESULTS_PATH = MODEL_DIR / "anova_results_v1.0.json"  # ANOVA 검증 결과 저장 경로 (API /anova가 읽는다)
FAIRNESS_RESULTS_PATH = MODEL_DIR / "fairness_results_v1.0.json"   # 공정성 완화 전/후 결과 저장 경로 (API /fairness, /fairness/mitigation이 읽는다)

# Kaggle 데이터셋 이름
GMSC_COMPETITION = "GiveMeSomeCredit"                   # Give Me Some Credit
HOME_CREDIT_COMPETITION = "home-credit-default-risk"    # Home Credit Default Risk

# MLflow
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")  # MLflow 서버 주소 (.env로 바꿀 수 있음)
REGISTERED_MODEL_NAME = "credit_risk_model"   # Model Registry에 등록할 최종 모델 이름
MODEL_ALIAS = "production"                    # 최종 모델 표시 (alias)

# ANOVA 통계 검증, 최종 모델 선정 (src/statistics/anova.py)
ANOVA_ALPHA = 0.05                                                   # 유의수준. p-value가 이보다 작으면 유의한 차이로 보고 Tukey HSD를 한다
ETA_SQUARED_LEVELS = {"Small": 0.01, "Medium": 0.06, "Large": 0.14}   # η² 해석 기준 (과제 해석 가이드). 0.01 미만은 Negligible
DEFAULT_FINAL_MODEL = "xgboost"                                      # 기존 최종 모델. 평균 AUC 1위와 유의한 차이가 없으면 이 모델을 유지한다

# 데이터 분할
RANDOM_STATE = 42                 # 무작위 작업의 시드값 (결과 재현용)
SPLIT_RATIO = (0.70, 0.15, 0.15)  # Train / Validation / Test
CV_FOLDS = 5                      # Stratified K-Fold 교차검증 fold 수 (튜닝, 최종 학습, ANOVA가 같은 fold를 쓴다)

# 공통 컬럼
TARGET = "SeriousDlqin2yrs"       # 타겟: 2년 내 90일 이상 연체 여부
LATE_COLS = [                     # 연체 횟수 컬럼 3개
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]

# 전처리 경계값 (근거: notebooks/eda.ipynb)
INVALID_AGE = 0             # 나이 0은 오류로 보고 행을 삭제한다
REVOLVING_CLIP = 2          # 한도 사용률 2 초과 ~ 100 이하는 2로 자른다
REVOLVING_OUTLIER = 100     # 한도 사용률 100 초과는 오류로 보고 중앙값으로 대체한다
INCOME_INVALID_MAX = 300    # 월소득 0 ~ 300은 실제 소득이 아닌 것으로 본다
CLIP_QUANTILE = 0.999       # DebtRatio, monthly_debt_payment 상한 분위수
LATE_UNKNOWN_CODES = [96, 98]   # 연체 컬럼의 특수 코드. 0으로 바꾸고 is_late_unknown 표시

# 공정성 분석용 연령대
AGE_GROUP_BINS = [0, 34, 54, float("inf")]   # 연령대 경계: ~34 / 35~54 / 55~
AGE_GROUP_LABELS = ["20-34", "35-54", "55+"]  # 연령대 이름

# 씬파일러
THIN_FILER_RATIO = 0.3                      # 전체 중 씬파일러로 만들 비율
THIN_AGE_CAP = 30                           # 씬파일러 확률 계산 때 나이 상한. 30세 이후는 씬파일러 비율이 비슷함 (근거: notebooks/eda_home_credit.ipynb 7-1)
THIN_DEPENDENTS_CAP = 3                     # 씬파일러 확률 계산 때 부양가족 상한. 4명 이상은 드물어 계수가 불안정함
THIN_FILER_COEFS = {"age": -0.1348, "income_pct": -0.6517, "dependents": -0.0724, "debt_ratio_pct": 0.4298}   # 씬파일러 확률 로지스틱 회귀 계수 (근거: notebooks/eda_home_credit.ipynb 7-2)

# 대안 변수
ALT_COLS = [                # 생성할 대안 변수 5개
    "telecom_payment_rate", "utility_payment_rate", "spending_consistency",
    "regular_payment_count", "app_login_frequency",
]
ALT_SCORE_CORR_MAX = 0.9    # 대안 변수와 신용 점수의 상관(ρ) 상한. 1이면 대안 변수가 신용 점수의 복사본이 된다
ALT_TARGET_CORR = {         # 대안 변수별 타겟과의 목표 상관계수 (절댓값). 부도 예측 근거가 있으면 0.4, 없으면 0.3 (근거: README.md). ρ = 목표 ÷ r 계산에 쓴다
    "telecom_payment_rate": 0.4, "utility_payment_rate": 0.4, "spending_consistency": 0.3,
    "regular_payment_count": 0.3, "app_login_frequency": 0.3,
}
ALT_NOISE_CORR = [          # 대안 변수끼리의 노이즈 상관 (ALT_COLS 순서)
    [1.0, 0.5, 0.3, 0.0, 0.0],
    [0.5, 1.0, 0.3, 0.0, 0.0],
    [0.3, 0.3, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 1.0],
]
TELECOM_MEAN, TELECOM_STD = 0.85, 0.15   # telecom_payment_rate의 평균, 표준편차
UTILITY_MEAN, UTILITY_STD = 0.80, 0.20   # utility_payment_rate의 평균, 표준편차
SPENDING_MONTHS = 12                     # spending_consistency 계산에 쓰는 소비액 개월 수
SPENDING_VOL_MEDIAN = 0.5                # 소비가 들쭉날쭉한 정도의 중앙값
SPENDING_VOL_SCALE = 0.5                 # z에 따라 들쭉날쭉한 정도가 변하는 폭
REGULAR_PAYMENT_MAX = 20                 # regular_payment_count 최댓값
APP_LOGIN_MAX = 30                       # app_login_frequency 최댓값
INCOME_LEVEL_BINS = [3600, 10800]        # income_level 경계. Pew 중산층 정의: 중위 소득 5,400의 2/3 ~ 2배
AGE_FACTOR = {"20-34": 1.0, "35-54": 0.5, "55+": 0.0}   # app_login_frequency의 연령대별 age_factor

# 피처
RAW_NUMERIC_COLS = [                     # 원본 숫자 컬럼 10개 (타겟 제외)
    "RevolvingUtilizationOfUnsecuredLines", "age", "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio", "MonthlyIncome", "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfDependents",
]
SCALE_COLS = RAW_NUMERIC_COLS + ["monthly_debt_payment"] + ALT_COLS   # StandardScaler를 적용할 컬럼
FLAG_COLS = [                            # 0/1 표시 컬럼 (스케일링하지 않음)
    "is_revolving_outlier", "is_income_invalid", "is_income_missing",
    "is_dependents_missing", "is_late_unknown", "is_thin_filer",
]
FEATURE_COLS = SCALE_COLS + FLAG_COLS    # 모델에 넣을 피처 전체 (통합 그룹)
TRADITIONAL_COLS = RAW_NUMERIC_COLS + ["monthly_debt_payment"] + FLAG_COLS   # 전통 그룹 (ANOVA 검증 1, 씬파일러 AUC 비교용)
CREDIT_SCORE_COLS = [col for col in TRADITIONAL_COLS if col != "is_thin_filer"]   # 신용 점수 모델 입력 (씬파일러 결측 처리 전이라 is_thin_filer는 모두 0)
FEATURE_GROUPS = {                       # 피처 그룹 (ANOVA 검증 1, 씬파일러 AUC 비교용)
    "traditional": TRADITIONAL_COLS,     # 전통: 원본 금융 데이터 + 파생 컬럼 + 표시 컬럼 (17개)
    "alternative": ALT_COLS,             # 대안: 시뮬레이션한 대안 변수 (5개)
    "combined": FEATURE_COLS,            # 통합: 전통 + 대안 (22개)
}
PROTECTED_COLS = ["gender", "age_group"]   # 보호 속성 (공정성 분석 전용, 피처 아님)

# 편향
BIAS_RATIO = 0                                          # 편향 강도 (0: 편향 없음, 1: 최대 편향)
BIAS_MAX_SHIFT = 1.0                                    # bias_ratio = 1일 때 z를 낮추는 양
BIAS_GROUPS = {"gender": ["female"], "age_group": ["20-34"]}   # 편향을 줄 집단

# 공정성 검증, Bias Mitigation (src/fairness/)
PROTECTED_GROUPS = {"gender": ["female"], "age_group": ["20-34"]}   # DI Ratio의 보호 집단. 같은 속성의 나머지가 비보호 집단 (편향을 줄 집단과 같다)
DI_RANGE = (0.8, 1.25)               # DI Ratio 정상 범위. 벗어나면 WARNING (0.8: four-fifths rule, 1.25 = 1 ÷ 0.8)
EO_MAX_DIFF = 0.10                   # Equalized Odds: 집단 간 TPR·FPR 차이 상한. 넘으면 WARNING
MITIGATION_ATTRIBUTE = "age_group"   # Reweighting으로 완화할 보호 속성 (편향 강도 0 데이터에서 기준을 벗어난 속성)

# API 서버 (src/api/)
DECISION_THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.5"))  # 부도 확률이 이 값 이상이면 REJECTED (train.py와 같은 환경 변수)
CREDIT_SCORE_MAX = 1000                                             # 신용 점수 = 내림((1 - 부도 확률) × 1000) (src/models/scoring.py)
RISK_GRADES = [   # (등급, 신용 점수 하한, 위험 수준). 위에서부터 처음 만족하는 등급. E(500 미만) = 부도 확률 0.5 초과 = 거절
    ("A", 900, "LOW"),       # 부도 확률 10% 미만
    ("B", 800, "LOW"),       # 10% ~ 20%
    ("C", 650, "MEDIUM"),    # 20% ~ 35%
    ("D", 500, "MEDIUM"),    # 35% ~ 50%. 승인되는 구간이라 중위험(주황). 빨강(고위험)은 거절 구간 E에만 써서 색과 판정이 어긋나지 않게 한다 (2026-12-06)
    ("E", 0, "HIGH"),        # 50% 이상
]
METRICS_RESULTS_PATH = MODEL_DIR / "metrics_results_v1.0.json"     # Test 성능·곡선·혼동행렬 (API /metrics가 읽는다)
REVIEW_STATS_PATH = MODEL_DIR / "review_stats_v1.0.json"           # 심사 통계 (Test 고객을 신청 고객으로 본 승인율·등급·거절 사유). API /review-stats가 읽는다
SHAP_GLOBAL_PATH = MODEL_DIR / "shap_global_v1.0.json"             # 전체 항목별 영향도 (변수별 평균 |SHAP|·비중·방향). API /explain/global이 읽는다
NEAR_THRESHOLD_BAND = 0.05          # 심사 통계의 "기준 근처 고객": |부도 확률 - DECISION_THRESHOLD| <= 이 값
PLOT_DIR = PROJECT_ROOT / "docs"                                    # 전역 SHAP 그림 위치 (notebooks/08_shap_global.py가 저장)
SUMMARY_PLOT_PATH = PLOT_DIR / "shap_summary.png"
DEPENDENCE_PLOT_PATHS = [   # Dependence Plot 그림 (중요도 1위, 2위 순서). 변수 이름은 SHAP_GLOBAL_PATH의 dependence에서 읽는다
    PLOT_DIR / "shap_dependence_top1.png",
    PLOT_DIR / "shap_dependence_top2.png",
]
APP_DB_PATH = Path(os.getenv("APP_DB_PATH", str(PROJECT_ROOT / "data" / "app" / "applications.db")))   # 신청 건 저장 (SQLite, Git 제외)
PERFORMANCE_TARGETS = {"auc": 0.78, "ks": 0.28, "psi": 0.1, "thin_filer_auc_uplift": 0.03}   # 과제 성능 목표 (psi만 '미만')
AUC_DROP_MAX = 0.02                 # 공정성 보정 후 허용하는 AUC 하락폭
