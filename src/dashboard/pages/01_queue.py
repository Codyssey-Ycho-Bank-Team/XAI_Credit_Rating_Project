"""심사역 01 심사 대기 목록. 고객이 낸 신청서(GET /applications)를 보여주고, 심사하기 -> 02 심사 실행, 결과 보기 -> 03 심사 결과."""

from html import escape

import streamlit as st

from api_client import show_error
from common import empty, header, html, setup, sidebar
from store import STATUS_APPROVED, STATUS_PENDING, STATUS_REJECTED, list_applications

setup("심사 대기 목록")
sidebar(0)
header("심사 대기 목록")

COLS = "140px 100px 130px 120px 90px 200px 90px 140px"   # 피그마 열 너비
STATUS_TONE = {STATUS_PENDING: "yellow", STATUS_REJECTED: "red", STATUS_APPROVED: "green"}
KINDS = ["전체", STATUS_PENDING, STATUS_REJECTED, STATUS_APPROVED]

apps = list_applications()
if apps is None:
    show_error("retry_queue")
    st.stop()
counts ={k: (len(apps) if k == "전체" else sum(a["status"] == k for a in apps)) for k in KINDS}


def status_text(app: dict) -> str:
    if app["status"] == STATUS_PENDING:
        return STATUS_PENDING
    return f'{app["status"]} · {app["predict"]["risk_grade"]}등급'


def money(v) -> str:
    return "없음" if v is None else f"${v:,.0f}"


def action(app: dict) -> str:
    if app["status"] == STATUS_PENDING:
        return f'<a class="act" href="review_run?app={app["id"]}" target="_self">심사하기 <span class="arrow">→</span></a>'
    return f'<a class="act" href="review_result?app={app["id"]}" target="_self">결과 보기 <span class="arrow">→</span></a>'


with st.container(border=True, key="card_list"):
    html('<div class="card-title">신청 목록</div>')

    c1, c2 = st.columns([320, 710], vertical_alignment="bottom")
    query = c1.text_input("검색", placeholder="신청번호 또는 고객명").strip()
    with c2, st.container(key="filter_pills"):
        picked = st.pills("상태 필터", [f"{k} {counts[k]}" for k in KINDS], default=f"전체 {counts['전체']}",
                          label_visibility="collapsed")
    kind = (picked or "전체").split()[0]

    rows = [a for a in apps
            if (kind == "전체" or a["status"] == kind) and (not query or query in a["id"] or query in a["name"])]

    head = "".join(f"<div>{h}</div>" for h in ["신청번호", "고객", "신청 일시", "부양가족", "월소득", "상태 · 등급", "담당", ""])
    body = "".join(
        f"""
        <div class="tbl-row" style="grid-template-columns:{COLS}">
            <div class="mono">{a["id"]}</div>
            <div>{escape(a["name"])}</div>
            <div class="mono">{a["applied_at"]:%m.%d %H:%M}</div>
            <div>{"없음" if a["dependents"] is None else f'{a["dependents"]}명'}</div>
            <div>{money(a["monthly_income"])}</div>
            <div><span class="pill {STATUS_TONE[a["status"]]}">● {status_text(a)}</span></div>
            <div>{a["reviewer"] or "-"}</div>
            <div>{action(a)}</div>
        </div>
        """
        for a in rows
    )
    html(f'<div><div class="tbl-head" style="grid-template-columns:{COLS}">{head}</div>{body}</div>')
    if not rows:
        html(empty("아직 들어온 신청이 없습니다. 고객이 대출 신청을 내면 여기에 표시됩니다."
                   if not apps else "조건에 맞는 신청이 없습니다."))
