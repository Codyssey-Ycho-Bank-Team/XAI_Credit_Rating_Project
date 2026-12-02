"""신청 건: 고객이 낸 신청서가 심사역의 대기 목록에 올라오고, 심사역의 심사 결과가 고객 결과 안내에 보인다.

저장은 API가 SQLite에 한다 (/applications 엔드포인트, src/storage/applications.py). 대시보드는 API로만 읽고 쓴다 (MSA).
그래서 브라우저 탭·창이 달라도(고객 창, 심사역 창) 같은 신청 건을 보고, 대시보드 서버를 다시 켜도 남는다.
목록과 상태는 계속 바뀌므로 캐시하지 않는다. API 호출이 실패하면 None을 돌려준다.
"""

from datetime import datetime
from urllib.parse import quote

from api_client import EXPLAIN_TIMEOUT, call_api

STATUS_PENDING = "대기"
STATUS_APPROVED = "승인"
STATUS_REJECTED = "거절"


def _parse(app: dict | None) -> dict | None:
    """API의 날짜 문자열(ISO)을 datetime으로 바꾼다 (화면에서 %m.%d %H:%M 형식으로 쓴다)."""
    if app is None:
        return None
    for key in ("applied_at", "decided_at"):
        if app.get(key):
            app[key] = datetime.fromisoformat(app[key])
    return app


def create_application(name: str, age: int, dependents: int | None, monthly_income: float | None) -> dict | None:
    """고객 신청서 저장 (POST /applications)."""
    body = {"name": name, "age": age, "dependents": dependents, "monthly_income": monthly_income}
    return _parse(call_api("POST", "/applications", body))


def get_application(app_id: str | None) -> dict | None:
    """신청 1건 (GET /applications/{id}). 번호가 없거나 없는 번호면 None."""
    return _parse(call_api("GET", f"/applications/{quote(app_id, safe='')}")) if app_id else None


def list_applications() -> list[dict] | None:
    """신청 목록, 최근 신청이 위로 (GET /applications)."""
    apps = call_api("GET", "/applications")
    return None if apps is None else [_parse(app) for app in apps]


def review_application(app_id: str, customer: dict, reviewer: str) -> dict | None:
    """심사 실행 (POST /applications/{id}/review). API가 점수·등급·거절 사유·Waterfall을 계산해 저장하고 결과를 돌려준다."""
    body = {"customer": customer, "reviewer": reviewer}
    return _parse(call_api("POST", f"/applications/{quote(app_id, safe='')}/review", body, timeout=EXPLAIN_TIMEOUT))
