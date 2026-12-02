"""API 요청·응답 Pydantic 스키마 (Swagger UI localhost:8000/docs에 그대로 표시된다).

응답 키는 과제 필수 키 + docs/dashboard_ui_spec 2-1장에서 확장한 키다.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# 요청: 고객 1명의 원래 값 15개 (src/explainer/reasons.py INPUT_COLS)
# ---------------------------------------------------------------------------
class CustomerInput(BaseModel):
    """원본 컬럼명 그대로 받는다. 연체 3개·월소득·부양가족은 결측(null) 허용 (씬파일러, 정보 없음)."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "age": 29, "MonthlyIncome": 2500, "DebtRatio": 0.8, "RevolvingUtilizationOfUnsecuredLines": 0.95,
                "NumberOfOpenCreditLinesAndLoans": 3, "NumberRealEstateLoansOrLines": 0,
                "NumberOfTime30-59DaysPastDueNotWorse": 3, "NumberOfTime60-89DaysPastDueNotWorse": 1,
                "NumberOfTimes90DaysLate": 2, "NumberOfDependents": 2,
                "telecom_payment_rate": 0.55, "utility_payment_rate": 0.5, "spending_consistency": 40,
                "regular_payment_count": 2, "app_login_frequency": 3,
            }
        },
    )

    age: float = Field(ge=18, le=120, description="나이")
    MonthlyIncome: float | None = Field(None, ge=0, description="월소득 (미국 달러, 원본 단위). 없으면 null")
    DebtRatio: float = Field(ge=0, description="소득 대비 부채 비율 (0.35 = 35%). 극단값이 있어 상한 없음")
    RevolvingUtilizationOfUnsecuredLines: float = Field(ge=0, description="신용한도 사용률 (0.71 = 71%)")
    NumberOfOpenCreditLinesAndLoans: int = Field(ge=0, description="보유 대출·신용한도 수")
    NumberRealEstateLoansOrLines: int = Field(ge=0, description="부동산 담보대출 수")
    late_30_59: int | None = Field(None, ge=0, alias="NumberOfTime30-59DaysPastDueNotWorse", description="30~59일 연체 횟수")
    late_60_89: int | None = Field(None, ge=0, alias="NumberOfTime60-89DaysPastDueNotWorse", description="60~89일 연체 횟수")
    NumberOfTimes90DaysLate: int | None = Field(None, ge=0, description="90일 이상 연체 횟수")
    NumberOfDependents: int | None = Field(None, ge=0, description="부양가족 수. 없으면 null")
    telecom_payment_rate: float = Field(ge=0, le=1, description="통신비 정상납부율 (0~1)")
    utility_payment_rate: float = Field(ge=0, le=1, description="공과금 납부율 (0~1)")
    spending_consistency: float = Field(ge=0, le=100, description="소비 일관성 점수 (0~100)")
    regular_payment_count: int = Field(ge=0, le=20, description="정기결제 건수 (0~20)")
    app_login_frequency: int = Field(ge=0, le=30, description="앱 로그인 빈도 (0~30)")

    def to_raw(self) -> dict:
        """원본 컬럼명 dict (explain()·전처리기 입력)."""
        return self.model_dump(by_alias=True)


# ---------------------------------------------------------------------------
# 응답
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str = Field(examples=["healthy"])
    model_version: str
    timestamp: str


class PredictResponse(BaseModel):
    credit_score: int = Field(ge=0, le=1000)
    approval_status: Literal["APPROVED", "REJECTED"]
    default_probability: float = Field(ge=0, le=1)
    risk_grade: Literal["A", "B", "C", "D", "E"]
    risk_level: Literal["LOW", "MEDIUM", "HIGH"] = Field(description="화면 색상 구분용 위험 수준 (등급에서 결정)")
    is_thin_filer: bool = Field(description="연체 컬럼 2개 이상 결측이면 씬파일러")
    threshold: float
    model_version: str
    timestamp: str


class RejectionReason(BaseModel):
    rank: int
    feature: str
    feature_name_kr: str
    current_value: float | None
    reference_value: float | None
    shap_contribution: float = Field(description="신용 관점 부호: 음수 = 부도 위험을 올림 (불리)")
    explanation: str
    current_value_text: str = Field(description="화면 표시용 현재값 (예: 71%)")
    reference_value_text: str = Field(description="화면 표시용 기준값 (동일 연령대 승인 고객 중앙값)")


class LocalExplainResponse(BaseModel):
    """고객 1명의 설명 (POST /explain/local). 전역 그림은 GET /explain/global."""

    approval_status: Literal["APPROVED", "REJECTED"]
    default_probability: float
    rejection_reasons: list[RejectionReason]
    total_rejection_factors: int
    shap_values: dict[str, float]
    waterfall_plot: str = Field(description="개별 고객 Waterfall Plot (base64 PNG, SHAP 원래 부호: + = 부도 위험 ↑)")


class FeatureImportance(BaseModel):
    feature: str = Field(description="원래 컬럼명")
    feature_name_kr: str
    group: Literal["traditional", "alternative"]
    mean_abs_shap: float
    share: float = Field(description="전체 평균 |SHAP| 중 비중 (0~1)")
    direction: Literal["up", "down"] | None = Field(description="값이 클수록 부도 위험 ↑(up)/↓(down). 값이 한 가지뿐이면 null")


class DependencePlot(BaseModel):
    rank: int = Field(description="평균 |SHAP| 순위 (1, 2)")
    feature: str
    feature_name_kr: str
    color_feature: str | None = Field(description="점 색으로 쓴 변수 (shap.dependence_plot의 auto)")
    color_feature_kr: str | None
    image: str | None = Field(description="Dependence Plot (base64 PNG, 학습 때 만든 그림)")


class GlobalExplainResponse(BaseModel):
    """전체 항목별 영향도 (GET /explain/global). Test 고객 표본으로 계산한 저장 결과."""

    model: str
    sample_size: int = Field(description="평균 |SHAP|를 계산한 Test 고객 수")
    importance: list[FeatureImportance] = Field(description="변수 22개, 평균 |SHAP| 큰 순서")
    group_share: dict[str, float] = Field(description="전통(traditional)·대안(alternative) 변수의 영향력 비중")
    dependence: list[DependencePlot]
    summary_plot: str | None = Field(description="SHAP Summary Plot (base64 PNG, 학습 때 만든 그림)")


class FairnessResponse(BaseModel):
    attribute: Literal["gender", "age_band"]
    group_approval_rates: dict[str, float]
    di_ratio: float
    equalized_odds_tpr_diff: float
    equalized_odds_fpr_diff: float
    is_fair: bool
    checks: dict[str, bool] = Field(description="지표별 기준 충족 여부 (di_ratio, tpr_diff, fpr_diff)")
    criteria: dict[str, float]
    protected_groups: list[str]
    model: str
    threshold: float = Field(description="공정성 계산에 쓴 승인 기준 부도 확률")
    n_test: int = Field(description="공정성을 계산한 Test 건수")


class FairnessSnapshot(BaseModel):
    di_ratio: float
    tpr_diff: float
    fpr_diff: float
    auc: float
    group_approval_rates: dict[str, float]
    is_fair: bool


class MitigationResponse(BaseModel):
    attribute: Literal["gender", "age_band"]
    method: str
    mitigated_attribute: Literal["gender", "age_band"] = Field(description="Reweighting을 적용한 보호 속성")
    before: FairnessSnapshot
    after: FairnessSnapshot
    auc_drop: float
    auc_drop_ok: bool = Field(description="보정 후 AUC 하락이 0.02 이내인지")


class MetricsResponse(BaseModel):
    auc: float
    ks: float
    precision: float
    recall: float
    f1: float
    psi: float
    thin_filer_auc_uplift: float
    thin_filer_auc_with_alt: float
    thin_filer_auc_without_alt: float
    roc_curve: dict[str, list[float]]
    pr_curve: dict[str, list[float]]
    confusion_matrix: dict[str, int]
    threshold: float
    targets: dict[str, float]
    meets_target: dict[str, bool]
    model: str


class NearThreshold(BaseModel):
    band: float = Field(description="기준(threshold)에서 위아래 폭. 0.05면 부도 확률 0.45~0.55")
    count: int
    ratio: float


class GradeCount(BaseModel):
    grade: Literal["A", "B", "C", "D", "E"]
    thin_filer: int
    normal: int
    total: int


class ReasonCount(BaseModel):
    feature: str = Field(description="원래 컬럼명. 상위 7개 밖은 other(기타)로 묶음")
    feature_name_kr: str
    count: int
    share: float


class ApprovedDefaultRate(BaseModel):
    all: float | None
    thin_filer: float | None
    normal: float | None


class AltDataEffect(BaseModel):
    """씬파일러만. 전통 변수만 쓴 모델 -> 최종 모델 (같은 Reweighting 가중치로 학습)."""

    thin_filer_count: int
    traditional_approval_rate: float
    final_approval_rate: float
    traditional_approved_default_rate: float | None
    final_approved_default_rate: float | None


class ReviewStatsResponse(BaseModel):
    """심사 통계 (GET /review-stats). Test 고객을 신청 고객으로 보고 최종 모델로 심사한 저장 결과."""

    model: str
    n: int
    threshold: float
    approval_rate: float
    approved_count: int
    rejected_count: int
    rejection_rate: float
    thin_filer_count: int
    thin_filer_ratio: float
    thin_filer_approval_rate: float
    normal_approval_rate: float
    near_threshold: NearThreshold
    grades: list[GradeCount]
    top1_reasons: list[ReasonCount] = Field(description="거절 고객의 거절 사유 1순위 분포")
    overall_default_rate: float | None = Field(description="Test 전체의 실제 부도율")
    approved_default_rate: ApprovedDefaultRate = Field(description="승인한 고객의 실제 부도율")
    alt_data_effect: AltDataEffect


class TukeyRow(BaseModel):
    comparison: str
    mean_diff: float
    p_adj: float
    significant: bool


class AnovaTest(BaseModel):
    test_name: str
    groups: list[str]
    group_means: dict[str, float]
    f_statistic: float
    p_value: float
    effect_size_eta_squared: float
    effect_size_interpretation: str
    is_significant: bool
    post_hoc_tukey: list[TukeyRow]
    interpretation: str


class AnovaResponse(BaseModel):
    test_1_feature_group: AnovaTest
    test_2_algorithm: AnovaTest
    selected_algorithm: str
    alpha: float


# ---------------------------------------------------------------------------
# 신청 건 (/applications). 저장: src/storage/applications.py (SQLite)
# ---------------------------------------------------------------------------
ApplicationStatus = Literal["대기", "승인", "거절"]


class ApplicationCreate(BaseModel):
    """고객이 신청서에 쓰는 값. 나머지 금융 정보와 대안 데이터는 심사역이 심사할 때 넣는다."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={"example": {"name": "장서영", "age": 27, "dependents": 0, "monthly_income": 2800}},
    )

    name: str = Field(min_length=1, max_length=30, description="고객 이름")
    age: int = Field(ge=18, le=120, description="나이")
    dependents: int | None = Field(None, ge=0, description="부양가족 수. 없으면 null")
    monthly_income: float | None = Field(None, ge=0, description="월소득 (미국 달러, 모델 학습 데이터와 같은 단위). 없으면 null")


class ApplicationSummary(BaseModel):
    """신청 목록 한 줄 (GET /applications). 심사 때 넣은 값과 설명(explain)은 1건 조회에서만 준다."""

    id: str = Field(description="신청번호 A-YYMM-0001")
    name: str
    masked_name: str = Field(description="가운데 글자를 가린 이름 (화면 표시용)")
    age: int
    dependents: int | None
    monthly_income: float | None
    applied_at: datetime = Field(description="신청 일시 (한국 시간, +09:00)")
    status: ApplicationStatus
    reviewer: str | None
    decided_at: datetime | None = Field(description="심사 일시 (한국 시간, +09:00). 대기 중이면 null")
    predict: PredictResponse | None = Field(description="심사 결과 (대기 중이면 null)")


class Application(ApplicationSummary):
    """신청 1건 (GET /applications/{id}, POST /applications/{id}/review)."""

    customer_input: dict[str, float | None] | None = Field(description="심사 때 넣은 값 15개 (원래 컬럼명)")
    explain: LocalExplainResponse | None = Field(description="거절 사유·SHAP 값·Waterfall Plot (대기 중이면 null)")


class ReviewRequest(BaseModel):
    """심사 실행: 고객 값 15개와 담당 심사역. API가 /predict·/explain/local과 같은 계산을 하고 신청 건에 저장한다."""

    customer: CustomerInput
    reviewer: str = Field(min_length=1, max_length=30, description="담당 심사역")
