"""신청 건 저장소. 고객이 낸 신청서가 심사역의 대기 목록에 올라오고, 심사역의 심사 결과가 고객 결과 안내에 보이도록
브라우저 세션(고객·심사역)끼리 같은 목록을 나눠 쓴다.

- 대시보드 서버 프로세스 메모리에 둔다 (st.cache_resource). 서버를 다시 시작하면 비워진다 (교육용 데모 범위).
- 모델·SHAP 계산은 하지 않는다. 판정은 API(/predict, /explain) 응답을 그대로 저장한다 (MSA).
"""

import threading
from datetime import datetime

import streamlit as st

STATUS_PENDING = "대기"
STATUS_APPROVED = "승인"
STATUS_REJECTED = "거절"


@st.cache_resource
def _db() -> dict:
    return {"apps": {}, "seq": 0, "lock": threading.Lock()}


def mask_name(name: str) -> str:
    """가운데 글자를 가린다: 장서영 -> 장*영, 홍길 -> 홍*, 남궁민수 -> 남**수."""
    name = (name or "").strip()
    if len(name) <= 1:
        return name or "-"
    if len(name) == 2:
        return name[0] + "*"
    return name[0] + "*" * (len(name) - 2) + name[-1]


def create_application(name: str, age: int, dependents: int | None, monthly_income: float | None) -> dict:
    """고객 신청서 저장. 신청번호는 A-YYMM-0001 형식."""
    db = _db()
    with db["lock"]:
        db["seq"] += 1
        now = datetime.now()
        app = {
            "id": f"A-{now:%y%m}-{db['seq']:04d}",
            "name": name.strip(),
            "masked_name": mask_name(name),
            "age": age,
            "dependents": dependents,
            "monthly_income": monthly_income,
            "applied_at": now,
            "status": STATUS_PENDING,
            "reviewer": None,
            "decided_at": None,
            "customer_input": None,   # 심사역이 채운 고객 정보 15개 (API 요청 그대로)
            "predict": None,          # POST /predict 응답
            "explain": None,          # POST /explain 응답
        }
        db["apps"][app["id"]] = app
    return app


def get_application(app_id: str | None) -> dict | None:
    return _db()["apps"].get(app_id) if app_id else None


def list_applications() -> list[dict]:
    """최근 신청이 위로."""
    return sorted(_db()["apps"].values(), key=lambda a: a["applied_at"], reverse=True)


def save_review(app_id: str, customer_input: dict, predict: dict, explain: dict, reviewer: str) -> dict:
    """심사 결과 저장. 상태는 API가 준 approval_status를 그대로 따른다."""
    db = _db()
    with db["lock"]:
        app = db["apps"][app_id]
        app.update(
            customer_input=customer_input,
            predict=predict,
            explain=explain,
            reviewer=reviewer,
            decided_at=datetime.now(),
            status=STATUS_APPROVED if predict["approval_status"] == "APPROVED" else STATUS_REJECTED,
        )
    return app
