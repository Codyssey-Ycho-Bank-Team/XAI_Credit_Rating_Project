# XAI 기반 대안신용평가 시스템

**금융 이력이 부족한 씬파일러(Thin-filer)의 부도 확률을 대안 데이터로 예측하고, 그 이유까지 설명하는 대출 심사 시스템**

코디세이 AI 응용 경진대회 · 유초은행 팀 (김태영 · 고윤 · 나은주 · 장서영 · 이서연)

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-EB5E28)
![SHAP](https://img.shields.io/badge/SHAP-0.52-7B61FF)
![Fairlearn](https://img.shields.io/badge/Fairlearn-0.15-2F6DB5)
![FastAPI](https://img.shields.io/badge/FastAPI-0.142-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.16-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker_Compose-2496ED?logo=docker&logoColor=white)

> 본 시스템은 교육 목적으로 개발되었으며, 실제 금융 의사결정에 사용할 수 없습니다.

## 목차

1. [프로젝트 소개](#프로젝트-소개)
2. [결과 화면](#결과-화면)
3. [주요 기능](#주요-기능)
4. [주요 결과](#주요-결과)
5. [시스템 구조](#시스템-구조)
6. [사용 기술](#사용-기술)
7. [실행 방법](#실행-방법)
8. [팀원별 역할](#팀원별-역할)
9. [한계](#한계)
10. [개발자 가이드](#개발자-가이드) (단계별 실행, 데이터 파이프라인, MLflow, 의존성 관리)

## 프로젝트 소개

### 문제: 씬파일러는 평가할 금융 기록이 부족하다

**씬파일러**는 사회 초년생, 프리랜서, 주부처럼 금융 거래 기록이 적어서 신용평가를 제대로 받기 어려운 사람입니다. 신용평가회사(CB)의 신용점수는 대출·카드 연체 같은 금융 기록으로만 계산되기 때문에, 갚을 능력이 있어도 기록이 없으면 점수가 낮거나 아예 없어 대출이 거절됩니다.

### 해결: 대안 데이터로 평가하고, 판단 근거를 설명한다

| 단계 | 내용 |
| --- | --- |
| 대안 데이터로 평가 | 통신비·공과금 납부율, 소비 일관성, 정기결제 건수, 금융앱 접속 빈도 5개를 전통 금융 변수와 함께 학습합니다. |
| 판단 근거 설명 (XAI) | SHAP으로 고객마다 부도 위험을 올린 항목 5개를 찾아 "통신비 정상납부율이 78%로, 동일 연령대 승인 고객 중앙값(92%) 대비 낮습니다"처럼 문장으로 알려 줍니다 (대출 거절 사유 고지). |
| 공정성 검증 | 성별·연령대별 승인율과 오류율을 DI Ratio, Equalized Odds로 검사합니다. 연령대가 기준을 벗어나서, Reweighting으로 완화한 모델을 최종 모델로 씁니다. |
| 통계 검증 | 알고리즘과 피처 그룹 사이의 성능 차이가 우연이 아닌지 One-way ANOVA와 Tukey HSD로 검정합니다. |
| 서비스 | 모델과 신청 건 저장소(SQLite)는 FastAPI 뒤에만 두고, 심사역·고객·MLOps 엔지니어용 Streamlit 화면이 HTTP로만 통신합니다 (MSA). `docker-compose up` 한 번으로 실행됩니다. |

### 핵심 결과 한눈에 보기

| 항목 | 결과 | 목표 |
| --- | --- | --- |
| 최종 모델 Test AUC (XGBoost + Reweighting) | **0.8545** | 0.78 이상 |
| 씬파일러 AUC 향상 (대안 데이터 추가 효과) | **+0.0401** (95% CI +0.029 ~ +0.052) | +0.03 이상 |
| KS / PSI | **0.5476 / 0.0007** | 0.28 이상 / 0.1 미만 |
| ANOVA (알고리즘별 · 피처 그룹별) | **p = 0.001 / p < 0.001** | p < 0.05 |
| 연령대 DI Ratio (Reweighting 전 → 후) | **0.693 → 0.904** | 0.8 ~ 1.25 |
| API 응답 시간 (`/predict` · `/explain/local`) | **0.02초 · 0.63초** | 2초 이하 |

- 데이터: Kaggle [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) 150,000명. 대안 데이터는 원본에 없어서 **시뮬레이션으로 생성했습니다** (실제 데이터 아님).
- 수치 출처: MLflow 최종 run과 `models/*.json` 결과 파일, 노트북 결과 주석 (Test 22,500명, 부도 판정 기준 확률 0.5). 응답 시간은 로컬 PC의 Docker에서 측정한 값입니다.

## 결과 화면

역할(심사역 / 대출 신청 고객 / MLOps 엔지니어)을 고르면 그 역할의 첫 화면이 새 탭으로 열립니다. 고객 탭에서 낸 신청이 심사역 탭의 대기 목록에 올라오고, 심사 결과가 고객 탭에 바로 보입니다 (신청 건은 API가 SQLite에 저장). 아래는 실제로 실행한 화면이며, 고객 이름은 가명입니다.

### 심사역: 심사 대기 목록 → 심사 실행 → 심사 결과

| 심사 대기 목록 | 심사 실행 |
| --- | --- |
| ![심사 대기 목록](docs/images/01_queue.png) | ![심사 실행](docs/images/02_review_run.png) |

고객이 낸 신청이 대기 목록에 올라옵니다. [심사하기]를 누르면 고객이 쓴 값(나이·월소득·부양가족 수)은 그대로 두고, 나머지 금융 정보와 대안 데이터를 넣어 심사합니다.

![심사 결과](docs/images/03_review_result.png)

API가 부도 확률, 신용 점수(0~1000), 리스크 등급(A~E), 승인 여부, 거절 사유 Top 5, 개별 고객 Waterfall Plot을 계산해 신청 건에 저장합니다. 나이는 바꿀 수 없는 보호 속성이라 거절 사유에서 제외합니다.

### 심사역: 전체 항목별 영향도 · 심사 통계

| 전체 항목별 영향도 | 심사 통계 |
| --- | --- |
| ![전체 항목별 영향도](docs/images/04_impact.png) | ![심사 통계](docs/images/05_review_stats.png) |
| 변수 22개의 평균 \|SHAP\|와 방향, SHAP Summary Plot, Dependence Plot 1·2위 | Test 고객 22,500명을 신청 고객으로 본 승인율, 씬파일러 비율·승인율, 등급별 고객 수, 거절 사유 1순위, 승인 고객의 실제 부도율, 대안 데이터 효과 |

### MLOps 엔지니어: 모델 성능 · 공정성 · 통계 검증

| 모델 성능 | 공정성 (연령대) |
| --- | --- |
| ![모델 성능](docs/images/20_mlops_performance.png) | ![공정성](docs/images/21_mlops_fairness.png) |
| Test AUC·KS·PSI·씬파일러 AUC 향상, ROC·PR 곡선, 혼동행렬 | 집단별 승인율, DI Ratio·Equalized Odds와 기준 충족 여부, Reweighting 전/후 비교 |

![통계 검증](docs/images/22_mlops_stats.png)

ANOVA 검증 2개(피처 그룹별, 알고리즘별)의 F·p·η²와 Tukey HSD 사후 검정 결과를 보여 줍니다.

### 대출 신청 고객

| 대출 신청 | 결과 안내 |
| --- | --- |
| ![대출 신청](docs/images/10_customer_apply.png) | ![결과 안내](docs/images/11_customer_result.png) |

고객은 이름·나이·부양가족 수·월소득만 넣습니다. 심사가 끝나면 결과 안내 화면이 저절로 바뀝니다. 거절 사유는 고객 화면에 보여 주지 않고, 문의 방법(전화, 앱)을 안내합니다.

## 주요 기능

| 기능 | 내용 | 코드 |
| --- | --- | --- |
| 대안 데이터 시뮬레이터 | 씬파일러 30% 선정(Home Credit 데이터로 구한 나이·소득·부양가족 계수), 전통 변수로 만든 신용 점수 + 노이즈를 Cholesky 분해와 Copula로 변환해 대안 변수 5개 생성. 타겟을 직접 섞지 않아 정답 누수가 없음. `thin_filer_ratio`, `bias_ratio`로 씬파일러 비율과 집단 편향 조절 | `src/data/simulator.py` |
| 전처리 파이프라인 | 부도율(약 6.7%)을 유지하는 70:15:15 Stratified 분할. 결측·이상치 기준값(중앙값, 상한, 평균·표준편차)은 Train으로만 계산해 세 데이터에 똑같이 적용 (데이터 누수 방지) | `src/data/` |
| 모델 학습 파이프라인 | 모델 3개(Logistic Regression, XGBoost, LightGBM) × 불균형 처리 2가지(가중치, SMOTE) = 6개 조합을 5-Fold Stratified CV로 튜닝. SMOTE는 CV의 학습 fold 안에서만 적용. 결과는 모두 MLflow에 기록 | `src/models/` |
| ANOVA 기반 검증 | 피처 그룹별(전통 / 대안 / 통합)·알고리즘별 fold AUC로 One-way ANOVA, p < 0.05면 Tukey HSD. 최종 알고리즘 선정 근거로 사용 | `src/statistics/anova.py` |
| SHAP 기반 XAI 모듈 | TreeExplainer로 전역(Summary, Dependence)·지역(Waterfall) 해석. 부도 위험을 올린 항목 5개를 "현재 값 vs 동일 연령대 승인 고객 중앙값" 문장으로 생성 | `src/explainer/` |
| 공정성 검증 · Bias Mitigation | 성별·연령대별 DI Ratio(0.8~1.25), Equalized Odds(TPR·FPR 차이 0.10 이하) 계산, 기준을 벗어나면 WARNING 로그. 연령대 × 정답 조합마다 가중치를 주는 Reweighting으로 완화하고, 완화한 모델을 최종 모델로 Model Registry에 등록 | `src/fairness/` |
| 대출 심사 API | 엔드포인트 13개: 심사(`/predict`, `/explain/local`), 설명·통계(`/explain/global`, `/review-stats`), 공정성·성능·검증(`/fairness`, `/fairness/mitigation`, `/metrics`, `/anova`), 신청 건(`/applications` 4개), `/health`. Swagger UI 제공. **과제와 다름**: 과제의 `POST /explain`을 고객별과 전체로 나눔 | `src/api/` |
| 신청 건 저장 | 고객 신청서, 심사 때 넣은 값 15개, 심사 결과를 SQLite에 신청 1건 = 1행으로 저장. DB에는 API만 접근 | `src/storage/` |
| 대시보드 | 심사역·고객·MLOps 엔지니어 3가지 역할 화면 (Figma 디자인 적용). 고객 신청 → 심사역 심사 → 고객 결과 안내가 이어짐. 모델 파일을 직접 읽지 않고 API로만 통신 | `src/dashboard/` |

## 주요 결과

### 1. 모델 성능 (Test 22,500명, 최종 모델)

| 지표 | 값 | 목표 | 의미 |
| --- | --- | --- | --- |
| AUC-ROC | 0.8545 | 0.78 이상 | 부도 고객과 정상 고객을 구분하는 능력 |
| KS Statistic | 0.5476 | 0.28 이상 | 두 집단의 예측 점수 분포가 가장 크게 벌어진 정도 |
| PSI | 0.0007 | 0.1 미만 | Train과 Test의 예측 분포 차이 (모델 안정성) |
| Precision / Recall (기준 확률 0.5) | 0.2086 / 0.7473 | - | 부도율이 6.7%로 낮아서, 부도를 놓치지 않는 쪽(Recall)을 우선한 기준 |

**최종 모델 선정**: 6개 조합 중 세 모델 모두 가중치 방식이 SMOTE보다 CV AUC가 0.003~0.007 높았습니다. 알고리즘별 ANOVA에서 LightGBM(0.8475)과 XGBoost(0.8471)는 유의한 차이가 없었고, 둘 다 Logistic Regression(0.8379)보다 유의하게 높았습니다. 평균 AUC 1위와 유의한 차이가 없으면 기존 최종 모델을 유지하는 규칙에 따라 **XGBoost + scale_pos_weight**를 골랐습니다 (SHAP TreeExplainer로 정확한 설명 가능). 이 모델이 연령대 공정성 기준을 벗어나서, 같은 설정에 Reweighting 가중치를 주고 다시 학습한 모델을 **최종 모델**로 씁니다 (5번). 자세한 과정은 [`docs/model_selection.md`](docs/model_selection.md)에 있습니다.

### 2. 대안 데이터 효과: 씬파일러에게만 도움이 된다

| 고객 | 전통 변수만 (17개) | 전통 + 대안 (22개) | AUC 향상 (95% 신뢰구간) |
| --- | --- | --- | --- |
| 씬파일러 (6,668명) | 0.7896 | 0.8298 | **+0.0401** (+0.029 ~ +0.052) |
| 일반 고객 | 0.8721 | 0.8655 | −0.0066 (−0.010 ~ −0.003) |

- 두 모델 모두 최종 모델과 같은 Reweighting 가중치로 학습해, 피처 조합만 다르게 비교했습니다.
- Test를 1,000번 복원추출(부트스트랩)한 신뢰구간이 씬파일러는 전부 0보다 커서, 대안 데이터의 효과는 확실합니다. 금융 이력이 충분한 일반 고객에게는 효과가 없었습니다.
- 목표(+0.03)는 점추정으로 달성했고, 부트스트랩 1,000번 중 97%가 +0.03 이상이었습니다. 다만 신뢰구간 하한(+0.029)이 0.03보다 조금 낮아, "목표를 확실히 넘는다"고까지는 말하지 않습니다.

### 3. ANOVA 통계 검증 (5-Fold CV AUC)

모든 CV 학습에 최종 모델과 같은 Reweighting 가중치를 줬습니다 (AUC는 가중치 없이 계산).

| 검증 | 비교 | F | p | η² | 결과 |
| --- | --- | --- | --- | --- | --- |
| 검증 1 · 피처 그룹별 | 전통 0.8383 / 대안 0.8343 / 통합 0.8471 | 22.02 | < 0.001 | 0.79 | 통합이 두 그룹보다 유의하게 높음 (전통과 대안은 차이 없음) |
| 검증 2 · 알고리즘별 | LR 0.8379 / XGBoost 0.8471 / LightGBM 0.8475 | 11.92 | 0.001 | 0.67 | 트리 모델 두 개가 LR보다 유의하게 높음 |

### 4. XAI: 모델이 무엇을 보고 판단하는가

| SHAP Summary (전역) | 거절된 씬파일러의 Waterfall (지역) |
| --- | --- |
| ![SHAP Summary](docs/shap_summary.png) | ![Waterfall](docs/shap_waterfall_rejected_thin.png) |

- 평균 |SHAP| 기준 상위 4개가 모두 대안 변수(금융앱 월 접속 횟수, 통신비·공과금 정상납부율, 정기 결제 건수)이고, 방향도 금융 상식과 맞습니다 (납부율이 높을수록, 연체가 적을수록 위험 ↓).
- 거절된 Test 고객 5,388명의 거절 사유 1순위는 금융앱 월 접속 횟수(41.0%), 90일 이상 연체 횟수(13.1%), 30~59일 연체 횟수(12.9%) 순이었습니다.
- 다만 대안 변수는 시뮬레이션에서 전통 변수 정보를 담도록 만들어져 SHAP 중요도가 부풀려질 수 있습니다. 그래서 대안 데이터가 **새로 더한 정보**의 크기는 SHAP 중요도가 아니라 위 2번의 AUC 향상으로 판단합니다.

### 5. 공정성 검증과 Bias Mitigation

| 보호 속성 | 지표 | 완화 전 | Reweighting 후 | 기준 |
| --- | --- | --- | --- | --- |
| 성별 (female vs male) | DI Ratio | 1.013 | 1.009 | 0.8 ~ 1.25 |
| 연령대 (20-34 vs 나머지) | DI Ratio | **0.693** | **0.904** | 0.8 ~ 1.25 |
| 연령대 | TPR 차이 / FPR 차이 | 0.296 / 0.305 | 0.055 / 0.018 | 각각 0.10 이하 |
| 연령대 | 20-34세 승인율 | 54.9% | 69.6% | - |
| 성능 | AUC / 승인 고객 중 부도율 | 0.8637 / 1.98% | 0.8545 / 2.22% | - |

- 성별은 기준을 충족했고, 연령대는 20-34세의 승인율이 다른 연령대보다 크게 낮아 기준을 벗어났습니다. 원본 데이터에서 20-34세의 실제 부도율이 더 높은 영향이 큽니다.
- Reweighting(학습할 때 연령대 × 부도 여부 조합마다 가중치를 줌)으로 다시 학습하면 AUC를 0.009 잃는 대신 모든 기준을 충족합니다. 심사할 때 연령대 정보가 필요 없고, 모든 고객에게 같은 기준 확률을 씁니다.
- 그래서 완화 후 모델(`models/xgboost_reweighted_v1.0.joblib`)을 심사에 쓰는 **최종 모델**로 정했습니다. 승인 고객 중 부도율이 1.98%에서 2.22%로 오르는 대가가 있지만, AUC·KS는 과제 목표를 그대로 넘습니다.

### 6. 테스트

`pytest` 67개 전부 통과 (`tests/`: XAI 거절 사유, 공정성 지표, ANOVA, API 엔드포인트, 신청 건 흐름, 심사 통계 계산).

## 시스템 구조

```mermaid
flowchart LR
    subgraph offline["학습 (데이터가 있는 PC에서 한 번)"]
        A["Give Me Some Credit<br/>150,000명"] --> B["대안 데이터 시뮬레이터<br/>씬파일러 · 대안 변수 5개"]
        B --> C["전처리<br/>Stratified 분할 · Train 기준값"]
        C --> D["튜닝 · 학습<br/>3모델 × 불균형 처리 2가지"]
        D --> E["ANOVA · 공정성 완화(최종 모델)<br/>SHAP 기준값 · 심사 통계"]
    end
    D -- 실험 기록 --> M[("MLflow<br/>:5000")]
    D --> F[["models/<br/>모델 · 전처리기 · 결과 JSON"]]
    E --> F
    F --> API["FastAPI<br/>:8000"]
    API -- 신청 건 저장·조회 --> DB[("SQLite<br/>data/app/")]
    U(("사용자<br/>심사역 · 고객 · MLOps")) --> UI["Streamlit<br/>:8501"]
    UI -- HTTP 요청 --> API
```

- **MSA 구조**: 대시보드는 모델·SHAP 라이브러리 없이 API와 HTTP로만 통신하고, 등급·기준 충족 판정도 API가 합니다. 신청 건 DB(SQLite)에도 API만 접근합니다. API, 대시보드, MLflow가 각각 다른 컨테이너에서 실행됩니다.
- **데이터 없이 실행**: API는 Git에 있는 `models/`(모델, 전처리기, 결과 JSON)와 `docs/`(전역 SHAP 그림)만 읽습니다. 그래서 원본 데이터 없이 `docker-compose up`만으로 전체 시스템이 실행됩니다. 신청 건은 `data/app/applications.db`(Git 제외)에 쌓입니다.
- **신용 점수와 등급**: 신용 점수 = 내림((1 − 부도 확률) × 1000). A(900 이상) · B(800 이상) · C(650 이상) · D(500 이상) · E(500 미만 = 부도 확률 0.5 초과 = 거절). 내림이라 거절된 고객은 모두 E등급입니다.

## 사용 기술

| 분야 | 기술 |
| --- | --- |
| 언어 · 환경 | Python 3.14, uv (의존성 잠금) |
| 데이터 · 모델링 | pandas, NumPy, SciPy, scikit-learn, XGBoost, LightGBM, imbalanced-learn (SMOTE) |
| 설명가능성 (XAI) | SHAP (TreeExplainer), Matplotlib |
| 공정성 | Fairlearn (MetricFrame) |
| 통계 검증 | SciPy (One-way ANOVA), Tukey HSD |
| 실험 추적 | MLflow (실험 기록, Model Registry) |
| 서비스 | FastAPI, Pydantic, Uvicorn, Streamlit, SQLite, Docker Compose |
| 테스트 · 협업 | pytest, GitHub (Pull Request 기반 협업), Figma (화면 설계) |

## 실행 방법

### Docker로 실행 (권장)

[Docker Desktop](https://www.docker.com/products/docker-desktop/)만 있으면 됩니다. 데이터 파일과 `.env` 없이 Git에 있는 파일만으로 실행됩니다.

```bash
git clone https://github.com/Codyssey-Ycho-Bank-Team/XAI_Credit_Rating_Project.git
cd XAI_Credit_Rating_Project
docker-compose up
```

| 서비스 | 주소 |
| --- | --- |
| 대시보드 | http://localhost:8501 |
| API (Swagger UI) | http://localhost:8000/docs |
| MLflow UI | http://localhost:5000 |

- 처음 실행할 때 이미지를 만들어서 몇 분 걸립니다. 코드를 바꾼 뒤에는 `docker-compose up --build`로 다시 만듭니다.
- 대시보드에서 역할을 고르고 **선택**을 누르면 그 역할의 첫 화면이 새 탭으로 열립니다 (인증 없음). 고객 탭에서 대출을 신청하고, 심사역 탭의 **심사 대기 목록**에서 [심사하기] → **심사 실행**을 누르면 결과가 저장되고 고객 탭에도 바로 보입니다.
- 신청 건은 `data/app/applications.db`에 저장되어 다시 켜도 남습니다. 처음부터 다시 하려면 이 파일을 지웁니다.

### API 사용 예시

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "age": 27, "MonthlyIncome": 2800, "DebtRatio": 0.62, "RevolvingUtilizationOfUnsecuredLines": 0.71,
  "NumberOfOpenCreditLinesAndLoans": 3, "NumberRealEstateLoansOrLines": 0,
  "NumberOfTime30-59DaysPastDueNotWorse": 1, "NumberOfTime60-89DaysPastDueNotWorse": 0,
  "NumberOfTimes90DaysLate": 0, "NumberOfDependents": 0,
  "telecom_payment_rate": 0.78, "utility_payment_rate": 0.85, "spending_consistency": 54,
  "regular_payment_count": 4, "app_login_frequency": 9
}'
```

| 엔드포인트 | 메서드 | 내용 |
| --- | --- | --- |
| `/health` | GET | 서버 상태, 최종 모델 이름 |
| `/predict` | POST | 신용 점수, 승인 여부, 부도 확률, 리스크 등급 |
| `/explain/local` | POST | 거절 사유 Top 5(자연어), SHAP 값, 개별 Waterfall Plot |
| `/explain/global` | GET | 변수 22개의 평균 \|SHAP\|와 방향, Summary Plot, Dependence Plot 1·2위 |
| `/review-stats` | GET | 심사 통계 (승인율, 씬파일러 비율·승인율, 등급별 고객 수, 거절 사유 1순위, 대안 데이터 효과) |
| `/fairness` | GET | 최종 모델의 집단별 승인율, DI Ratio, Equalized Odds (`?attribute=gender` 또는 `age_band`) |
| `/fairness/mitigation` | GET | Reweighting 전/후 공정성 지표와 AUC |
| `/metrics` | GET | AUC, KS, Precision, Recall, F1, PSI, 씬파일러 AUC 향상, ROC·PR 곡선, 혼동행렬 |
| `/anova` | GET | 검증 1·2의 F, p, η², Tukey HSD |
| `/applications` | POST · GET | 고객 신청서 저장 · 신청 목록 |
| `/applications/{id}` | GET | 신청 1건 (신청서, 심사 때 넣은 값, 심사 결과) |
| `/applications/{id}/review` | POST | 심사 실행: API가 점수·거절 사유·Waterfall을 계산해 저장 (이미 심사한 신청이면 409) |

- **과제와 다름**: 과제의 `POST /explain`을 고객별(`/explain/local`)과 전체(`/explain/global`)로 나눴습니다. `/review-stats`와 `/applications`는 대시보드 화면을 위해 더한 엔드포인트입니다.

### 개발 환경에서 실행

학습부터 다시 하려면 [개발자 가이드](#개발자-가이드)의 1~12단계를 따릅니다. 요약하면 다음과 같습니다.

```bash
uv venv --python 3.14 && .venv\Scripts\activate      # macOS, Linux: source .venv/bin/activate
uv pip install -r requirements-dev.txt && uv pip install -e . --no-deps
python -m src.data.pipeline                              # 데이터 (Kaggle API 키 필요)
docker-compose up -d mlflow                              # 실험 기록 서버
python -X utf8 -m src.models.tune                        # 튜닝 (약 15~20분)
python -m src.models.train                               # 모델 3개(완화 전) 학습
python -X utf8 -m src.statistics.anova                   # ANOVA로 알고리즘 선정
python -X utf8 -m src.fairness.mitigation                # 완화 = 최종 모델, Registry 등록
python -X utf8 -m pytest                                 # 테스트
```

## 팀원별 역할

| 이름 | GitHub | 역할 | 주요 작업 |
| --- | --- | --- | --- |
| 나은주 | [eunjoona](https://github.com/eunjoona) | 데이터 전처리 | EDA, 컬럼별 결측·이상치 처리 규칙, 초기 시뮬레이터·전처리 파이프라인 |
| 고윤 | [k-yoon03](https://github.com/k-yoon03) | 모델 학습·검증, XAI, 공정성 | 6개 조합 튜닝과 최종 학습, 씬파일러 AUC 향상·부트스트랩 검증, KS·PSI·PR 분석, SHAP 해석과 거절 사유 생성, 공정성 검증과 Bias Mitigation |
| 김태영 | [TaeyeongKim0318](https://github.com/TaeyeongKim0318) | ANOVA 통계 검증, MLflow 실험 추적 | ANOVA·Tukey HSD와 최종 모델 선정 규칙, MLflow 기록 구조와 Model Registry, 데이터 파이프라인·시뮬레이터 개편 |
| 장서영 | [seoyoung000](https://github.com/seoyoung000) | MSA 배포, 테스트, Git 관리 | FastAPI 서버, Streamlit 대시보드(Figma 디자인), Docker 구성, API 테스트 |
| 이서연 | [seoyeon0225](https://github.com/seoyeon0225) | MSA 배포, 테스트, Git 관리 | FastAPI 서버, Streamlit 대시보드(Figma 디자인), Docker 구성, API 테스트 |

## 한계

- **대안 데이터는 시뮬레이션입니다.** 전통 변수로 만든 신용 점수에 노이즈를 더해 만들었기 때문에, 실제 통신·공과금 데이터에서도 같은 효과가 나온다는 보장은 없습니다.
- 공정성 기준(DI 0.8, Equalized Odds 0.10)은 관행적인 기준입니다. 실제 부도율 차이가 있는 집단 사이에서 어느 정도의 차이를 허용할지는 기술이 아닌 정책의 문제입니다. 이 프로젝트는 기준을 맞추는 쪽(완화 모델을 최종 모델로)을 골랐고, 그 대가로 AUC 0.009와 승인 고객 부도율 0.24%p를 잃었습니다.
- 로그인은 역할 선택만 있고 인증이 없습니다. 신청 건 저장은 SQLite 파일 하나라, 여러 서버가 동시에 쓰는 실제 서비스 규모에는 맞지 않습니다.

---

# 개발자 가이드

아래는 학습부터 다시 실행하거나 코드를 고칠 사람을 위한 상세 문서입니다.

## 단계별 실행

### `cs-training.csv`만 쓰는 이유

Kaggle 데이터에는 `cs-training.csv`와 `cs-test.csv`가 있습니다. `cs-test.csv`는 대회 제출용이라 정답(`SeriousDlqin2yrs`, 2년 내 90일 이상 연체 여부)이 비어 있어서, 학습과 평가에 쓸 수 없습니다. 그래서 `cs-training.csv`를 Train / Validation / Test로 직접 나눠 씁니다.

### 1. 설치

Python 3.14와 [uv](https://docs.astral.sh/uv/)가 필요합니다.

```bash
uv venv --python 3.14
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS, Linux
uv pip install -r requirements-dev.txt
uv pip install -e . --no-deps
```

마지막 줄은 이 프로젝트를 패키지로 설치해서, 어느 위치에서 실행해도 `from src...` import가 동작하게 합니다.

### 2. 환경 변수

`.env.example`을 복사해 `.env`를 만들고 Kaggle API 키를 넣습니다. 자세한 내용은 [환경 변수](#환경-변수)를 봅니다.

### 3. 데이터 파이프라인

```bash
python -m src.data.pipeline
```

- 원본이 없으면 Kaggle에서 자동으로 받습니다 (`data/raw/cs-training.csv`).
- 결과는 `data/processed/`와 `models/preprocessor_v1.0.joblib`에 저장됩니다.
- 마지막 출력에서 세 데이터 모두 피처 22개, 결측치 0개인지 확인합니다.

### 4. MLflow 서버

모델을 학습하기 전에 켭니다. 기록 방법은 [MLflow 실험 기록](#mlflow-실험-기록)을 봅니다.

```bash
docker-compose up -d mlflow
```

### 5. 튜닝과 학습

```bash
python -X utf8 -m src.models.tune     # 모델 3개 × 불균형 처리 2가지 튜닝 -> models/best_params.json (약 15~20분)
python -m src.models.train            # 모델 3개(완화 전) 학습·평가·저장, MLflow 기록
```

- `-X utf8`: 한글 Windows에서 scikit-learn이 내부 파일을 cp949로 읽다가 MLflow autolog가 멈추는 문제를 막습니다.
- `models/best_params.json`이 이미 있으면 튜닝을 건너뛰고 `train`만 실행해도 됩니다.
- 결과는 `models/{모델명}_v1.0.joblib`(완화 전 모델)와 MLflow(`localhost:5000`)에 저장됩니다. 최종 모델은 7번(완화)에서 만듭니다.

### 6. ANOVA 통계 검증

```bash
python -X utf8 -m src.statistics.anova   # 검증 1·2 -> models/anova_results_v1.0.json (약 1분)
```

| 검증 | 비교 대상 | 목적 |
| --- | --- | --- |
| 검증 1 | 피처 그룹별: 전통 17개 / 대안 5개 / 통합 22개 (최종 알고리즘) | 대안 데이터 효용성 |
| 검증 2 | 알고리즘별: LR / XGBoost / LightGBM (통합 22개) | 최종 알고리즘 선정 근거 |

- 그룹마다 5-Fold Stratified CV의 fold별 AUC 5개로 One-way ANOVA(F-통계량, p-value, η²)를 계산하고, p < 0.05면 Tukey HSD 사후 검정을 합니다.
- 모든 CV 학습에 최종 모델과 같은 Reweighting 가중치를 줍니다 (AUC는 가중치 없이 계산).
- 최종 알고리즘: 평균 AUC 1위와 유의한 차이가 없으면 기존 최종 모델(`config.py`의 `DEFAULT_FINAL_MODEL`)을 유지하고, 유의하게 낮을 때만 1위로 바꿉니다. 7번(완화)이 이 알고리즘으로 최종 모델을 만듭니다.
- API에서는 저장된 결과를 그대로 돌려주면 됩니다 (데이터 파일 불필요).

```python
from src.statistics.anova import load_anova_results
result = load_anova_results()   # {"test_1": {...}, "test_2": {...}, "selected_algorithm": "xgboost", ...}
```

### 7. 공정성 검증, Bias Mitigation (최종 모델)

MLflow 서버가 켜져 있어야 합니다 (최종 모델을 Registry에 등록).

```bash
python -X utf8 -m src.fairness.mitigation   # 완화 전/후 비교 -> models/fairness_results_v1.0.json, 최종 모델 저장·Registry 등록
python -X utf8 notebooks/10_fairness.py     # 완화 전/후 비교표(Test·Validation), bias_ratio 효과 확인
```

| 항목 | 내용 |
| --- | --- |
| 보호 속성 | 성별(female/male), 연령대(20-34/35-54/55+). 보호 집단은 female, 20-34 (`config.py`의 `PROTECTED_GROUPS`) |
| DI Ratio | 보호 집단 승인율 ÷ 비보호 집단 승인율. 0.8 미만 또는 1.25 초과면 WARNING 로그 |
| Equalized Odds | 집단 간 TPR(정상 고객 승인율) 차이, FPR(부도 고객 승인율) 차이. 0.10 초과면 WARNING 로그 |
| 완화 | Reweighting: 연령대 × 정답 조합마다 가중치를 주고 다시 학습. 완화한 모델이 최종 모델입니다 (`models/xgboost_reweighted_v1.0.joblib`, `config.py`의 `FINAL_MODEL_PATH`, Registry `credit_risk_model@production`) |

- 노트북 06~09, 거절 사유 기준값, API 결과 파일이 모두 최종 모델을 읽으므로, 최종 모델을 다시 만들었으면 8~10번을 다시 실행합니다.
- API에서는 저장된 결과를 그대로 돌려주면 됩니다 (데이터 파일 불필요). `/fairness`는 최종 모델인 `after`, `/fairness/mitigation`은 `before`와 `after`를 씁니다.

```python
from src.fairness.mitigation import load_fairness_results
result = load_fairness_results()   # {"before": {"gender": {"di_ratio", ...}, "age_group": {...}}, "after": {...}, ...}
```

### 8. 모델 노트북

프로젝트 루트에서 실행합니다 (그림을 `docs/`에 저장하기 때문). 최종 모델을 다시 만들었으면 아래 노트북과 9, 10번을 다시 실행하고, 각 노트북 끝의 `[결과]` 주석 수치를 갱신합니다.

```bash
python notebooks/05_thin_filter_uplift.py            # 씬파일러 AUC uplift + 부트스트랩 신뢰구간
python notebooks/05-1_thin_filer_uplift_retuned.py   # 피처 그룹별로 다시 튜닝해 05와 비교 (약 9분)
python notebooks/06_ks_psi.py                        # KS, PSI
python notebooks/07_precision_recall.py              # Precision-Recall 곡선 -> docs/precision_recall_curve.png
```

- `03_baseline_model.py`, `04-*`는 옛 데이터로 진행한 기록입니다 (주석 수치는 폐기, `docs/model_selection.md` 참고).

### 9. XAI (SHAP, 거절 사유)

```bash
python -X utf8 notebooks/08_shap_global.py   # 전역 해석 그림 -> docs/shap_summary.png 등
python -X utf8 notebooks/09_shap_local.py    # 고객별 Waterfall 그림 + 거절 사유 예시
python -X utf8 -m src.explainer.reasons      # 거절 사유 비교 기준값 다시 만들기 (모델을 다시 학습했을 때만)
```

API에서는 고객의 원래 값 15개(`src/explainer/reasons.py`의 `INPUT_COLS`)를 dict로 넘기면 됩니다.

```python
from src.explainer.reasons import explain
result = explain({"age": 29, "MonthlyIncome": 2500, ..., "telecom_payment_rate": 0.55})
# {"approval_status", "default_probability", "rejection_reasons": [Top 5], "total_rejection_factors", "shap_values"}
```

- 데이터 파일 없이 `models/`의 모델·전처리기·`reason_reference_v1.0.json`만으로 동작합니다.
- 나이는 거절 사유에서 뺍니다. 바꿀 수 없는 보호 속성이기 때문이며, `shap_values`와 Waterfall 그림에는 남아 있습니다.
- 거절 사유의 기여도 부호는 과제 예시를 따라 신용 관점입니다 (음수 = 부도 위험을 올림 = 불리). Waterfall 그림은 SHAP 원래 부호입니다 (양수 = 부도 위험을 올림).

### 10. API 결과 파일

```bash
python -X utf8 -m src.models.export_metrics     # Test 성능·ROC·PR 곡선·혼동행렬, 씬파일러 uplift -> models/metrics_results_v1.0.json (API /metrics)
python -X utf8 -m src.models.export_dashboard   # 심사 통계, 변수별 평균 |SHAP| -> models/review_stats_v1.0.json, shap_global_v1.0.json (API /review-stats, /explain/global)
```

- API는 이 파일만 읽어서, 데이터 없이도 화면이 뜹니다. 최종 모델을 다시 만들었으면 다시 실행합니다.
- 씬파일러 uplift와 '대안 데이터로 달라진 씬파일러 승인율'의 전통 모델도 최종 모델과 같은 Reweighting 가중치로 학습합니다.

### 11. API, 대시보드 (Docker 없이)

```bash
uvicorn src.api.main:app --port 8000                 # 프로젝트 루트에서
cd src/dashboard && pip install -r requirements.txt  # 대시보드 의존성 (streamlit, requests)
streamlit run app.py                                 # API_BASE_URL 기본값 http://localhost:8000
```

- API는 `models/`(모델·전처리기·결과 JSON)와 `docs/`(전역 SHAP 그림)만 읽습니다 (데이터 파일 불필요). 신청 건은 `data/app/applications.db`(SQLite, 환경 변수 `APP_DB_PATH`로 바꿀 수 있음)에 저장합니다.
- 대시보드는 모델 파일·SHAP을 쓰지 않고 API와 HTTP로만 통신합니다 (MSA). 등급·기준 충족 여부 같은 판정도 API가 하고 화면은 표시만 합니다.
- 신용 점수 = 내림((1 − 부도 확률) × 1000) (`src/models/scoring.py`, API와 심사 통계가 같이 씀). 등급은 점수 구간으로 정합니다 (`config.py`의 `RISK_GRADES`).

| 등급 | 신용 점수 | 부도 확률 | 위험 수준 (화면 색) |
| --- | --- | --- | --- |
| A | 900 이상 | 10% 미만 | 저위험 (초록) |
| B | 800 ~ 899 | 10% ~ 20% | 저위험 (초록) |
| C | 650 ~ 799 | 20% ~ 35% | 중위험 (주황) |
| D | 500 ~ 649 | 35% ~ 50% | 중위험 (주황) |
| E | 500 미만 | 50% 초과 = 거절 | 고위험 (빨강) |

- 부도 확률이 정확히 0.5이면 500점(D등급)이지만 거절됩니다 (기준은 '부도 확률 0.5 이상이면 거절').
- 대시보드의 과제 5개 탭: 심사역 → 심사 실행·심사 결과(고객 심사), 심사 결과의 거절 사유 Top 5·Waterfall과 전체 항목별 영향도의 Summary·Dependence Plot(XAI 분석) / MLOps → 공정성, 모델 성능, 통계 검증. **과제와 다름**: 과제의 'XAI 분석' 탭 내용을 심사 결과 화면과 전체 항목별 영향도 화면 두 곳에 나눠 담았습니다.

### 12. 테스트

```bash
python -X utf8 -m pytest
```

## 디렉토리 구조

```
XAI_Credit_Rating_Project/
├── data/                        # Git에 올리지 않음
│   ├── raw/                     # Kaggle 원본 (자동 다운로드)
│   │   └── home_credit/         # Home Credit 원본 2개 (씬파일러 가중치 근거용)
│   ├── processed/               # 파이프라인 결과 (parquet 6개 + metadata.json)
│   └── app/                     # 신청 건 DB (applications.db, SQLite. API가 만듦)
├── docs/                        # 모델 실험 기록, 그림
│   └── images/                  # README 결과 화면 (실제 실행 캡처)
├── mlflow_data/                 # MLflow 기록 (mlflow.db + artifacts/), Git에 올림. 첫 학습 때 생성
├── models/
│   ├── preprocessor_v1.0.joblib # 학습된 전처리기 (API에서 새 고객 변환용)
│   ├── {모델명}_v1.0.joblib     # 완화 전 모델 3개 (logistic_regression, xgboost, lightgbm)
│   ├── best_params.json         # 튜닝 결과 (모델별 불균형 처리 방식, 하이퍼파라미터, fold별 CV AUC)
│   ├── anova_results_v1.0.json  # ANOVA 검증 1·2 결과 (API /anova용)
│   ├── fairness_results_v1.0.json # 공정성 완화 전/후 결과 (API /fairness, /fairness/mitigation용)
│   ├── xgboost_reweighted_v1.0.joblib # 최종 모델: Reweighting 완화 모델 (Registry production)
│   ├── metrics_results_v1.0.json # Test 성능·곡선·혼동행렬 (API /metrics용)
│   ├── review_stats_v1.0.json   # 심사 통계 (API /review-stats용)
│   ├── shap_global_v1.0.json    # 변수별 평균 |SHAP|, Dependence 1·2위 (API /explain/global용)
│   └── reason_reference_v1.0.json # 거절 사유 비교 기준값 (승인 고객의 연령대별 중앙값)
├── notebooks/
│   ├── eda.ipynb                # EDA: 컬럼별 전처리 규칙과 근거
│   ├── eda_home_credit.ipynb    # Home Credit 분석: 씬파일러 확률 계수의 근거
│   ├── 03_baseline_model.py     # 모델 3개 × 불균형 처리 2가지 비교 (옛 데이터 기준)
│   ├── 04-*_hyperparameter_*.py # 하이퍼파라미터 튜닝 (이전 방식, 지금은 src/models/tune.py)
│   ├── 05*_thin_filer_uplift*.py# 씬파일러 AUC 향상 측정
│   ├── 06_ks_psi.py             # KS, PSI
│   ├── 07_precision_recall.py   # Precision-Recall 곡선
│   ├── 08_shap_global.py        # SHAP 전역 해석 (Summary, Bar, Dependence)
│   ├── 09_shap_local.py         # SHAP 지역 해석 (Waterfall), 거절 사유 예시
│   └── 10_fairness.py           # 공정성 완화 전/후 비교, bias_ratio 효과 확인
├── src/
│   ├── config.py                # 경로, 임계값, 피처 목록 등 모든 설정값
│   ├── data/
│   │   ├── loader.py            # 원본 로드 (Give Me Some Credit, Home Credit / 없으면 Kaggle 다운로드)
│   │   ├── simulator.py         # 대안 변수 5개, 씬파일러, 보호 속성, 편향 생성
│   │   ├── preprocessor.py      # 오류 행 삭제, 분할, 전처리기(CreditPreprocessor)
│   │   └── pipeline.py          # 전체 순서 실행, 결과 저장/불러오기
│   ├── explainer/
│   │   ├── features.py          # 변수별 한글 이름·단위·표시 방식
│   │   ├── shap_explainer.py    # SHAP 계산, 전역·Waterfall 그림
│   │   └── reasons.py           # 거절 사유 Top 5 자연어 생성 (API /explain/local용 explain())
│   ├── fairness/
│   │   ├── metrics.py           # 집단별 승인율·TPR·FPR, DI Ratio, Equalized Odds (기준을 벗어나면 WARNING)
│   │   └── mitigation.py        # Reweighting 완화 전/후 비교, 최종 모델 저장·Registry 등록 (API /fairness용 load_fairness_results())
│   ├── api/
│   │   ├── main.py              # FastAPI 엔드포인트 13개 (심사, 설명, 심사 통계, 공정성, 성능, ANOVA, 신청 건)
│   │   ├── schemas.py           # Pydantic 요청·응답 스키마
│   │   └── service.py           # 공정성 기준 판정, ANOVA 해석 문장, 심사 실행 등 계산
│   ├── dashboard/               # Streamlit 대시보드 (API와 HTTP로만 통신)
│   │   ├── app.py               # 진입점: 역할 선택 (첫 화면을 새 탭으로 엶)
│   │   ├── api_client.py        # API 호출, 캐시, 에러 표시
│   │   ├── store.py             # 신청 건 API 호출 (/applications)
│   │   ├── common.py            # 공통 스타일, 사이드바(서버 상태), 위험도 색상
│   │   └── pages/               # 화면별 파일
│   ├── models/
│   │   ├── estimators.py        # 모델별 탐색 범위, 불균형 처리 방식, 모델 생성 (tune·train 공통)
│   │   ├── tune.py              # 모델 3개 × 불균형 처리 2가지 튜닝 -> best_params.json
│   │   ├── train.py             # 모델 3개(완화 전) 학습·평가·저장, MLflow 기록
│   │   ├── metrics.py           # AUC, KS, Precision, Recall, F1, PSI 계산
│   │   ├── export_metrics.py    # Test 성능·곡선·혼동행렬 -> models/metrics_results_v1.0.json (API /metrics용)
│   │   ├── export_dashboard.py  # 심사 통계, 변수별 평균 |SHAP| -> models/ (API /review-stats, /explain/global용)
│   │   ├── scoring.py           # 신용 점수(내림)·등급 규칙 (API와 심사 통계 공통)
│   │   └── tracking.py          # MLflow 연결, run 시작, 데이터 설정·모델 기록, 최종 모델 등록
│   ├── statistics/
│   │   └── anova.py             # ANOVA 검증 1·2, Tukey HSD, 최종 알고리즘 선정 (API /anova용 load_anova_results())
│   └── storage/
│       └── applications.py      # 신청 건 SQLite 저장소 (API만 사용)
├── tests/                       # pytest (python -X utf8 -m pytest)
├── .env.example                 # 환경 변수 템플릿
├── docker/                      # api.Dockerfile, dashboard.Dockerfile
├── docker-compose.yml           # API + 대시보드 + MLflow 실행 설정
├── pyproject.toml               # 의존성 원본
├── requirements.txt             # 실행용 잠금 파일 (uv 자동 생성)
└── requirements-dev.txt         # 개발용 잠금 파일 (uv 자동 생성)
```

## 환경 변수

| 이름 | 설명 | 필수 |
| --- | --- | --- |
| `KAGGLE_API_TOKEN` | 원본 데이터 자동 다운로드용 Kaggle API 키. Kaggle → Settings → API에서 발급합니다. 두 대회 페이지([Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit), [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk))에서 각각 규칙 동의(Join Competition)도 해야 받을 수 있습니다. | `data/raw/`에 원본 파일이 없을 때만 |
| `MLFLOW_TRACKING_URI` | 학습 코드가 기록을 보낼 MLflow 서버 주소. 없으면 `http://localhost:5000`을 씁니다. | 아니요 |
| `DECISION_THRESHOLD` | 승인/거절을 가르는 부도 확률 기준값. 없으면 0.5를 씁니다. 최종 학습의 Precision·Recall·F1, 공정성 계산, API `/predict`·`/explain/local`·심사 실행에 쓰입니다. | 아니요 |
| `API_BASE_URL` | 대시보드가 부를 API 주소. docker-compose에서는 `http://api:8000`(서비스명), 로컬 단독 실행은 기본값 `http://localhost:8000`. | 아니요 |
| `API_TIMEOUT`, `EXPLAIN_TIMEOUT` | 대시보드의 API 타임아웃(초). 기본 3초, 심사 실행(`/applications/{id}/review`)은 Waterfall 그림을 그려서 10초. | 아니요 |
| `APP_DB_PATH` | 신청 건 SQLite 파일 위치. 없으면 `data/app/applications.db`를 씁니다 (docker-compose는 이 폴더를 컨테이너에 연결). | 아니요 |
| `API_PORT`, `DASHBOARD_PORT`, `MLFLOW_PORT` | docker-compose가 내 PC에 여는 포트. 기본 8000, 8501, 5000. | 아니요 |

## 데이터 파이프라인

### 흐름

```
로더 → age = 0 행 삭제 → 분할(70:15:15, stratify) → 시뮬레이터 → 전처리(Train으로만 fit) → 저장
```

| 단계 | 내용 |
| --- | --- |
| 시뮬레이터 | 성별(50:50)과 연령대 → 씬파일러 30% 선택 (Home Credit에서 구한 나이·소득·부양가족·상환 부담 계수로 확률을 정함, 근거: `notebooks/eda_home_credit.ipynb`) → 신용 점수 (전통 변수로 학습한 로지스틱 회귀, Train으로만 학습) → 대안 변수 5개 (신용 점수 + 노이즈를 Cholesky + Copula로 변환, 신용 점수와의 상관 ρ = 변수별 목표 상관 ÷ r, `bias_ratio`만큼 특정 집단의 값을 낮춤) → 씬파일러의 연체 컬럼 3개를 결측으로 만듦 |
| 전처리 | `notebooks/eda.ipynb`의 규칙대로 결측치·이상치 처리, 표시 컬럼 추가, StandardScaler. 중앙값·분위수·평균·표준편차는 Train으로만 계산합니다 (데이터 누수 방지). |

설정값(씬파일러 비율, 편향 강도와 대상 등)은 모두 `src/config.py`에 있습니다.

### 대안 변수별 목표 상관계수

과제 요구사항(타겟과 상관계수 0.3 ~ 0.5) 안에서, 부도 예측에 쓸 수 있다는 근거가 있는 변수는 0.4, 근거가 없거나 약한 변수는 하한인 0.3으로 정했습니다 (`config.py`의 `ALT_TARGET_CORR`). 시뮬레이터는 이 값으로 신용 점수와의 상관 ρ(= 목표 상관 ÷ r, 상한 0.9)를 정합니다.

| 변수 | 목표 상관 (절댓값) | 실제 상관 (전체) | 근거 | 출처 |
| --- | --- | --- | --- | --- |
| `telecom_payment_rate` | 0.4 | −0.359 | 통신·공과금 납부 기록만으로도 카드·주택담보대출 연체를 예측할 수 있음 | [PERC (2015)](https://www.perc.net/wp-content/uploads/2015/05/Alt-Data-and-Traditional-Accounts.pdf) |
| `utility_payment_rate` | 0.4 | −0.351 | 위와 같음 (같은 연구에서 통신비와 함께 다룸) | [PERC (2015)](https://www.perc.net/wp-content/uploads/2015/05/Alt-Data-and-Traditional-Accounts.pdf) |
| `spending_consistency` | 0.3 | −0.287 | 소비 변동성을 직접 다룬 연구는 없음 (소상공인 계좌 잔액 변동성 연구만 있음) | [FinRegLab (2025)](https://finreglab.org/wp-content/uploads/2025/06/FinRegLab_2025-06-03_Press-Release_Study-Shows-Cash-Flow-Data-Can-Expand-Small-Business-Lending-1.pdf) |
| `regular_payment_count` | 0.3 | −0.254 | 정기결제 건수를 다룬 연구를 찾지 못함 | - |
| `app_login_frequency` | 0.3 | −0.258 | 앱 사용 행태 연구는 있으나 로그인 빈도만 따로 본 연구는 없고 예측력도 약함 | [ABFER (2019)](https://abfer.org/media/abfer-events-2019/annual-conference/special/28-P3-Fintech-and-Credit-Scoring-for-Millenial-Generation.pdf) |

**목표보다 낮게 나오는 이유와 용인하는 이유**
- 대안 변수는 신용 점수로만 만들고 타겟을 직접 섞지 않습니다. 그래서 타겟과의 상관은 신용 점수 자체의 상관(r ≈ 0.34)을 넘을 수 없고, Copula 변환(Beta, Poisson 등)을 거치며 조금 더 낮아집니다.
- 타겟을 직접 섞어 0.3 ~ 0.5를 맞추면, 5개 변수에 같은 타겟이 쌓여 통합 모델 AUC가 0.90까지 올라갑니다. 대안 변수만 쓴 모델이 전통 변수 모델보다 높아지는, 현실적이지 않은 결과입니다. 섞지 않으면 통합 AUC는 0.86입니다 (XGBoost, Test).
- 과제의 생성 로직 표도 `regular_payment_count`와 `app_login_frequency`는 타겟 없이 소득·연령대로만 만들어, 이 두 변수의 상관이 0.3에 못 미치는 설계입니다.
- 하한에서 가장 멀리 벗어난 변수도 0.05 이내(−0.254)입니다.

### 결과물 (`data/processed/`)

| 파일 | 고객 수 | 내용 | 용도 |
| --- | --- | --- | --- |
| `train.parquet` | 104,999 | 피처 22개 + `SeriousDlqin2yrs` + `gender` + `age_group` | 모델 학습 |
| `valid.parquet` | 22,500 | 위와 같음 | 모델 비교·튜닝 |
| `test.parquet` | 22,500 | 위와 같음 | 최종 성능 측정 |
| `*_raw.parquet` (3개) | 위와 같음 | 같은 고객의 전처리 전 원래 값 | XAI 거절 사유 문장 |
| `metadata.json` | - | 이 파일들을 만든 설정 (`thin_filer_ratio`, `bias_ratio` 등), 만든 시각 | 데이터 출처 기록 |

### 불러오는 방법

```python
from src.config import FEATURE_GROUPS, TARGET
from src.data.pipeline import load_processed_splits, load_raw_splits

splits = load_processed_splits()
X_train = splits["train"][FEATURE_GROUPS["combined"]]   # 모델 입력 22개
y_train = splits["train"][TARGET]                      # 정답 (1 = 부도)

raw = load_raw_splits()                                 # 원래 값 (예: 통신비 납부율 0.888 = 88.8%)
```

### 주의할 점

- `gender`, `age_group`은 공정성 분석용이라 **모델 입력에 넣지 않습니다.**
- `*_raw.parquet`의 원래 값도 설명 문장용이라 **모델 입력에 넣지 않습니다.**
- `is_thin_filer`는 피처에 포함됩니다. 씬파일러만 따로 평가할 때도 이 컬럼으로 나눕니다.
- 전통 / 대안 / 통합 모델 비교는 `FEATURE_GROUPS["traditional"]`(17개), `["alternative"]`(5개), `["combined"]`(22개)를 씁니다.
- SMOTE 같은 불균형 처리는 **Train에만** 적용합니다.
- 대안 데이터는 전통 변수로 만든 신용 점수에 노이즈를 더해 만든 **시뮬레이션 데이터**입니다 (실제 데이터 아님, 부도 여부를 직접 섞지 않음).

## MLflow 실험 기록

### 구조

```
학습 코드 ──기록──▶ MLflow 서버 (localhost:5000) ──저장──▶ mlflow_data/ (mlflow.db + artifacts/)
```

`mlflow_data/`는 Git에 올립니다. 평가자가 `docker-compose up`만 해도 학습 기록과 모델을 볼 수 있게 하기 위해서입니다.

### 기록 방법

```python
import mlflow
from src.models.tracking import log_data_settings, log_model, register_final_model, start_experiment, start_run

start_experiment("xgboost")                         # 서버 연결 + 실험 선택 (없으면 생성)
with start_run("xgb_smote_combined") as run:
    log_data_settings()                             # 데이터 설정 (thin_filer_ratio, bias_ratio 등)
    mlflow.log_params({"max_depth": 6, "imbalance": "smote", "feature_group": "combined"})
    mlflow.log_metrics({"auc": auc, "ks": ks, "f1": f1})
    log_model(model)                                # 모델 파일

register_final_model(run.info.run_id)               # 최종 모델 1개만 등록
```

- 기록은 항상 MLflow 서버를 거칩니다 (`tracking.py`의 함수가 서버에 연결합니다). 서버 없이 파일에 바로 기록하면 모델 파일 위치가 내 PC 경로로 저장돼서, 다른 PC에서는 모델 파일을 열 수 없습니다.
- `mlflow.start_run()`, `mlflow.sklearn.log_model()` 대신 `start_run()`, `log_model()`을 씁니다. MLflow가 자동으로 적는 내 PC 정보(OS 사용자 이름, 파일 전체 경로)를 Git 사용자 이름과 프로젝트 기준 경로로 바꿔 기록합니다. 튜닝 때 autolog가 자동으로 만드는 하위 run도 같습니다 (저장소가 공개라 PC 정보가 올라가지 않게).

### 기록 규칙

| 항목 | 규칙 |
| --- | --- |
| 실험 | 모델별 3개: `logistic_regression`, `xgboost`, `lightgbm` |
| run 구분 태그 | `run_type` (`tuning` / `final`), `imbalance_method`, `feature_group`, 최종 모델 run은 `mitigation: reweighting`. 튜닝 run 아래의 하위 run은 탐색한 조합 하나하나입니다 |
| params | 하이퍼파라미터, 불균형 처리 방법, 피처 그룹, 데이터 설정(`log_data_settings()`). 최종 모델 run은 완화 설정도 기록합니다 |
| metrics | `cv_auc`(fold별), `cv_auc_mean`, `cv_auc_std`, `test_auc`, `test_ks`, `test_precision`, `test_recall`, `test_f1`, `psi_train_test`. 최종 모델 run은 공정성 지표도 기록합니다 |
| artifacts | 모델 파일 (`log_model()`), 전처리기. 최종 모델 run은 `fairness_results_v1.0.json`도 기록합니다 |
| 최종 모델 | Reweighting 완화 모델을 `src/fairness/mitigation.py`가 `register_final_model()`로 `credit_risk_model`에 등록 (버전 3, alias `production`, 태그 `stage: Production`). 다시 등록하면 예전 버전의 태그는 `stage: Archived`로 바뀝니다. |

### 주의할 점

- `mlflow.db`는 파일 하나라서, 여러 명이 각자 기록해서 올리면 Git에서 합칠 수 없습니다. **최종 기록은 한 사람만 커밋합니다.**
- 데이터 설정을 바꾸기 전(PR #9 전: 편향 강도 0.1 등)에 기록한 옛 run도 남겨 두었습니다. params의 `data_bias_ratio` 등 데이터 설정과 날짜로 구분합니다.
- MLflow 3부터 Stage 기능이 폐지 예정(deprecated)이라, 최종 모델은 alias와 태그로 표시합니다.

## 의존성 관리

`pyproject.toml`이 원본이고, `requirements.txt`와 `requirements-dev.txt`는 uv로 자동 생성한 잠금 파일입니다. **잠금 파일은 직접 수정하지 않습니다.**

라이브러리를 추가할 때:

```bash
# 1. pyproject.toml의 dependencies(또는 dev)에 "이름==버전" 추가
# 2. 잠금 파일 다시 생성
uv pip compile pyproject.toml --universal --python-version 3.14 -o requirements.txt
uv pip compile pyproject.toml --extra dev --universal --python-version 3.14 -o requirements-dev.txt
# 3. 설치
uv pip install -r requirements-dev.txt
```
