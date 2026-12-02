"""신청 건 저장소 (SQLite). 고객 신청서, 심사 때 입력한 값, 심사 결과를 신청 1건 = 1행으로 저장한다.

API만 이 모듈을 쓴다 (대시보드 → API → DB). 대시보드는 /applications 엔드포인트로만 읽고 쓴다 (MSA).
파일 위치는 config.APP_DB_PATH (기본 data/app/applications.db, Git 제외). 표는 처음 연결할 때 만든다.

표 applications
  id                                  신청번호 A-YYMM-0001 (seq로 만든다)
  name, age, dependents, monthly_income   고객이 신청서에 쓴 값 (부양가족 수·월소득은 없으면 NULL, 월소득은 미국 달러)
  applied_at, decided_at              신청 일시, 심사 일시 (한국 시간 ISO 문자열, 예: 2026-12-03T04:34:00+09:00)
  status                              대기 / 승인 / 거절
  reviewer                            담당 심사역
  customer_input, predict, explain    심사 때 넣은 값 15개, /predict·/explain/local 응답 (JSON 문자열)
"""

import json
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.config import APP_DB_PATH

DB_PATH: Path = APP_DB_PATH   # 테스트는 이 값을 임시 파일로 바꾼다
KST = timezone(timedelta(hours=9), "KST")   # Docker 컨테이너 시계는 UTC라서, 화면에 한국 시간이 보이도록 시간대를 붙여 저장한다

STATUS_PENDING = "대기"
STATUS_APPROVED = "승인"
STATUS_REJECTED = "거절"
JSON_COLS = ("customer_input", "predict", "explain")

SCHEMA = """
CREATE TABLE IF NOT EXISTS applications (
    seq            INTEGER PRIMARY KEY AUTOINCREMENT,
    id             TEXT    NOT NULL UNIQUE,
    name           TEXT    NOT NULL,
    age            INTEGER NOT NULL,
    dependents     INTEGER,
    monthly_income REAL,
    applied_at     TEXT    NOT NULL,
    status         TEXT    NOT NULL,
    reviewer       TEXT,
    decided_at     TEXT,
    customer_input TEXT,
    predict        TEXT,
    explain        TEXT
)
"""


class ApplicationNotFound(Exception):
    """없는 신청번호."""


class AlreadyReviewed(Exception):
    """이미 심사한 신청을 다시 심사하려고 함."""


def _now() -> datetime:
    """지금 한국 시간 (시간대 포함)."""
    return datetime.now(KST)


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn


def _to_dict(row: sqlite3.Row) -> dict[str, Any]:
    app = dict(row)
    app.pop("seq", None)
    for col in JSON_COLS:
        app[col] = json.loads(app[col]) if app[col] else None
    app["masked_name"] = mask_name(app["name"])
    return app


def mask_name(name: str) -> str:
    """가운데 글자를 가린다: 장서영 -> 장*영, 홍길 -> 홍*, 남궁민수 -> 남**수."""
    name = (name or "").strip()
    if len(name) <= 1:
        return name or "-"
    if len(name) == 2:
        return name[0] + "*"
    return name[0] + "*" * (len(name) - 2) + name[-1]


def create_application(name: str, age: int, dependents: int | None, monthly_income: float | None) -> dict[str, Any]:
    """고객 신청서 저장. 신청번호는 A-YYMM-0001 형식 (끝 번호는 전체 신청 순번)."""
    now = _now()
    conn = _connect()
    try:
        with conn:   # 하나의 트랜잭션: 임시 번호로 넣고, 순번이 정해지면 신청번호로 바꾼다
            cur = conn.execute(
                "INSERT INTO applications (id, name, age, dependents, monthly_income, applied_at, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (f"tmp-{uuid.uuid4().hex}", name.strip(), age, dependents, monthly_income,
                 now.isoformat(timespec="seconds"), STATUS_PENDING),
            )
            app_id = f"A-{now:%y%m}-{cur.lastrowid:04d}"
            conn.execute("UPDATE applications SET id = ? WHERE seq = ?", (app_id, cur.lastrowid))
        return _to_dict(conn.execute("SELECT * FROM applications WHERE id = ?", (app_id,)).fetchone())
    finally:
        conn.close()


def get_application(app_id: str) -> dict[str, Any] | None:
    conn = _connect()
    try:
        row = conn.execute("SELECT * FROM applications WHERE id = ?", (app_id,)).fetchone()
        return _to_dict(row) if row else None
    finally:
        conn.close()


def list_applications() -> list[dict[str, Any]]:
    """최근 신청이 위로."""
    conn = _connect()
    try:
        return [_to_dict(row) for row in conn.execute("SELECT * FROM applications ORDER BY seq DESC")]
    finally:
        conn.close()


def save_review(app_id: str, customer_input: dict[str, Any], predict: dict[str, Any], explain: dict[str, Any],
                reviewer: str) -> dict[str, Any]:
    """심사 결과 저장. 상태는 /predict의 approval_status를 따른다. 대기 중인 신청만 저장한다."""
    status = STATUS_APPROVED if predict["approval_status"] == "APPROVED" else STATUS_REJECTED
    conn = _connect()
    try:
        with conn:
            cur = conn.execute(
                "UPDATE applications SET status = ?, reviewer = ?, decided_at = ?, customer_input = ?, predict = ?, "
                "explain = ? WHERE id = ? AND status = ?",
                (status, reviewer, _now().isoformat(timespec="seconds"),
                 json.dumps(customer_input, ensure_ascii=False), json.dumps(predict, ensure_ascii=False),
                 json.dumps(explain, ensure_ascii=False), app_id, STATUS_PENDING),
            )
        if cur.rowcount == 0:
            if conn.execute("SELECT 1 FROM applications WHERE id = ?", (app_id,)).fetchone() is None:
                raise ApplicationNotFound(app_id)
            raise AlreadyReviewed(app_id)
        return _to_dict(conn.execute("SELECT * FROM applications WHERE id = ?", (app_id,)).fetchone())
    finally:
        conn.close()
