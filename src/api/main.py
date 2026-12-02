"""대출 심사 API (FastAPI). 엔드포인트 13개.

실행:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000      # 로컬
    docker-compose up                                        # API + 대시보드 + MLflow
Swagger UI: http://localhost:8000/docs

모델·전처리기·결과 파일은 models/, 전역 SHAP 그림은 docs/에서 읽는다 (데이터 파일 불필요).
신청 건은 SQLite(config.APP_DB_PATH)에 저장한다. DB에는 API만 접근한다 (대시보드 → API → DB).

과제와 다름: 과제의 POST /explain을 고객별(POST /explain/local)과 전체(GET /explain/global)로 나눴다.
GET /review-stats와 /applications 4개는 대시보드 화면을 위해 더한 엔드포인트다.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query

from src.api import service
from src.api.schemas import (
    AnovaResponse, Application, ApplicationCreate, ApplicationSummary, CustomerInput, FairnessResponse,
    GlobalExplainResponse, HealthResponse, LocalExplainResponse, MetricsResponse, MitigationResponse, PredictResponse,
    ReviewRequest, ReviewStatsResponse,
)
from src.config import FINAL_MODEL_NAME
from src.storage import applications

logger = logging.getLogger("uvicorn.error")
DISCLAIMER = "본 시스템은 교육 목적으로 개발되었으며, 실제 금융 의사결정에 사용할 수 없습니다."
Attribute = Literal["gender", "age_band"]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        service.warm_up()
        logger.info("모델·SHAP·결과 파일 로드 완료")
    except Exception:   # 파일이 없어도 서버는 띄우고, 해당 엔드포인트만 503을 돌려준다
        logger.exception("warm-up 실패")
    yield


app = FastAPI(
    title="XAI 대안신용평가 API",
    description=f"신용평가·SHAP 설명·심사 통계·공정성·성능·ANOVA 조회와 신청 건 저장 API.\n\n> {DISCLAIMER}",
    version=FINAL_MODEL_NAME,
    lifespan=lifespan,
)


def _unavailable(error: Exception) -> HTTPException:
    logger.exception("요청 처리 실패")
    return HTTPException(status_code=503, detail=str(error))


@app.get("/health", response_model=HealthResponse, tags=["상태"])
def health() -> dict:
    return {"status": "healthy", "model_version": FINAL_MODEL_NAME, "timestamp": service.now()}


@app.post("/predict", response_model=PredictResponse, tags=["심사"])
def predict(customer: CustomerInput) -> dict:
    """신용 점수(0~1000, 내림), 승인 여부, 부도 확률(0~1), 리스크 등급(A~E)."""
    try:
        result = service.predict(customer.to_raw())
    except (FileNotFoundError, OSError) as error:
        raise _unavailable(error)
    return {**result, "model_version": FINAL_MODEL_NAME, "timestamp": service.now()}


@app.post("/explain/local", response_model=LocalExplainResponse, tags=["심사"])
def explain_local(customer: CustomerInput) -> dict:
    """고객 1명의 거절 사유 Top 5(자연어), SHAP 값, 개별 Waterfall Plot(base64 PNG)."""
    try:
        return service.explain_local(customer.to_raw())
    except (FileNotFoundError, OSError) as error:
        raise _unavailable(error)


@app.get("/explain/global", response_model=GlobalExplainResponse, tags=["설명"])
def explain_global() -> dict:
    """전체 항목별 영향도: 변수 22개의 평균 |SHAP|·비중·방향, Summary Plot, Dependence Plot 1·2위."""
    try:
        return service.explain_global()
    except (FileNotFoundError, OSError) as error:
        raise _unavailable(error)


@app.get("/review-stats", response_model=ReviewStatsResponse, tags=["심사 통계"])
def review_stats() -> dict:
    """심사 통계: 승인율, 씬파일러 비율·승인율, 기준 근처 고객, 등급별 고객 수, 거절 사유 1순위, 승인 고객 부도율, 대안 데이터 효과."""
    try:
        return service.review_stats()
    except (FileNotFoundError, OSError) as error:
        raise _unavailable(error)


@app.get("/fairness", response_model=FairnessResponse, tags=["공정성"])
def fairness(attribute: Attribute = Query("gender", description="보호 속성: gender(성별) 또는 age_band(연령대)")) -> dict:
    """집단별 승인율, DI Ratio, Equalized Odds(TPR·FPR 차이). 최종 모델(완화 후), Test 기준."""
    try:
        return service.fairness(attribute)
    except (FileNotFoundError, OSError) as error:
        raise _unavailable(error)


@app.get("/fairness/mitigation", response_model=MitigationResponse, tags=["공정성"])
def fairness_mitigation(attribute: Attribute = Query("gender", description="보호 속성: gender 또는 age_band")) -> dict:
    """Bias Mitigation(Reweighting) 전/후 공정성 지표와 AUC."""
    try:
        return service.mitigation(attribute)
    except (FileNotFoundError, OSError) as error:
        raise _unavailable(error)


@app.get("/metrics", response_model=MetricsResponse, tags=["성능"])
def metrics() -> dict:
    """Test 성능(AUC, KS, Precision, Recall, F1, PSI), 씬파일러 AUC uplift, ROC·PR 곡선, 혼동행렬."""
    try:
        return service.metrics()
    except (FileNotFoundError, OSError) as error:
        raise _unavailable(error)


@app.get("/anova", response_model=AnovaResponse, tags=["통계 검증"])
def anova() -> dict:
    """검증 1(피처 그룹별), 검증 2(알고리즘별) One-way ANOVA와 Tukey HSD."""
    try:
        return service.anova()
    except (FileNotFoundError, OSError) as error:
        raise _unavailable(error)


@app.post("/applications", response_model=Application, status_code=201, tags=["신청"])
def create_application(body: ApplicationCreate) -> dict:
    """고객 대출 신청서 저장 (상태: 대기). 심사역 대기 목록에 올라간다."""
    return applications.create_application(body.name, body.age, body.dependents, body.monthly_income)


@app.get("/applications", response_model=list[ApplicationSummary], tags=["신청"])
def list_applications() -> list[dict]:
    """신청 목록 (최근 신청이 위로). 심사 대기 목록 화면용."""
    return applications.list_applications()


@app.get("/applications/{app_id}", response_model=Application, tags=["신청"])
def get_application(app_id: str) -> dict:
    """신청 1건: 신청서, 심사 때 넣은 값, 심사 결과(점수·등급·거절 사유·Waterfall)."""
    app_ = applications.get_application(app_id)
    if app_ is None:
        raise HTTPException(status_code=404, detail=f"신청번호 {app_id}가 없습니다.")
    return app_


@app.post("/applications/{app_id}/review", response_model=Application, tags=["신청"])
def review_application(app_id: str, body: ReviewRequest) -> dict:
    """심사 실행: 고객 값 15개로 /predict·/explain/local과 같은 계산을 하고 결과를 신청 건에 저장한다.
    대기 중인 신청만 심사할 수 있다 (이미 심사했으면 409)."""
    try:
        return service.review_application(app_id, body.customer.to_raw(), body.reviewer)
    except applications.ApplicationNotFound:
        raise HTTPException(status_code=404, detail=f"신청번호 {app_id}가 없습니다.")
    except applications.AlreadyReviewed:
        raise HTTPException(status_code=409, detail=f"신청번호 {app_id}는 이미 심사했습니다.")
    except (FileNotFoundError, OSError) as error:
        raise _unavailable(error)
