"""피평가자(고객) 02 결과 안내. 이 세션에서 낸 신청 건(store)의 상태를 보여준다.

- 심사 중: 신청 정보 요약 ("심사가 진행 중이에요")
- 심사 완료: 심사역이 실행한 /predict 결과(승인 여부, 신용 점수, 등급). 내부 변수명·SHAP 수치는 고객에게 보여주지 않는다.
"""

import streamlit as st

from common import GRADE_BANDS, RISK_STYLE, banner, cust_body, cust_header, customer_nav, empty, html, setup
from store import STATUS_PENDING, get_application

setup("결과 안내", sidebar=False, max_width=1440)

TONE = {"LOW": "low", "MEDIUM": "mid", "HIGH": "high"}

st.markdown(
    """
<style>
.waiting { text-align: center; }
.waiting .h { font-size: 24px; line-height: 1.4; font-weight: 700; color: var(--color-text-heading); }
.waiting .d { font-size: 14px; line-height: 1.55; color: var(--color-text-secondary); margin: 16px 0 16px; }
.summary { display: flex; background: var(--color-bg-subtle); border-radius: var(--radius-md); padding: 16px 20px; text-align: left; }
.summary > div { flex: 1; }
.summary .l { font-size: 12px; color: var(--color-text-muted); }
.summary .v { font-size: 14px; color: var(--color-text-body); margin-top: 4px; }
.hero2 { border-radius: var(--radius-lg); padding: 24px; border: 1px solid #f5b5b5; background: var(--risk-high-bg); }
.hero2.approved { border-color: #9fdcbc; background: var(--risk-low-bg); }
.hero2 .h { font-size: 24px; line-height: 1.4; font-weight: 700; color: var(--color-text-heading); margin: 12px 0 20px; }
.tiles { display: flex; gap: 16px; }
.tile { flex: 1; background: #fff; border-radius: var(--radius-md); padding: 20px; }
.tile .l { font-size: 12px; color: var(--color-text-muted); margin-bottom: 8px; }
.tile .big { font-size: 30px; font-weight: 700; color: var(--color-text-heading); }
.tile .big small { font-size: 12px; font-weight: 400; color: var(--color-text-muted); margin-left: 6px; }
.tile .bar { margin-top: 10px; }
.tile .g { display: flex; align-items: center; gap: 12px; }
.tile .g .t { font-size: 14px; color: var(--color-text-heading); }
.tile .g .s { font-size: 12px; color: var(--color-text-muted); margin-top: 4px; }
.inquiry .t { font-size: 14px; font-weight: 700; color: var(--color-text-heading); }
.inquiry .d { font-size: 14px; color: var(--color-text-secondary); margin: 12px 0; }
.inquiry .c { font-size: 13px; color: var(--color-text-secondary); line-height: 26px; }
.inquiry .c b { display: inline-block; width: 52px; color: var(--color-text-heading); }
[data-testid="stMain"] div.st-key-card_inquiry { padding: 32px !important; }
div.st-key-back_link { min-height: 44px; justify-content: center; }
</style>
""",
    unsafe_allow_html=True,
)

# 이 세션에서 낸 신청 건. 새로고침해도 이어서 보이도록 주소(?app=)에도 남긴다
app = get_application(st.session_state.get("my_app") or st.query_params.get("app"))
if app:
    st.session_state["my_app"] = app["id"]
    st.query_params["app"] = app["id"]
customer_nav(1, app["masked_name"] if app else None)

with cust_body():
    if app is None:
        cust_header("심사 결과 안내", "신청 내역이 없어요.")
        with st.container(border=True, key="card_none"):
            html(empty("아직 낸 신청서가 없습니다. 대출 신청에서 신청서를 내면 결과를 여기서 확인할 수 있어요."))
            st.page_link("pages/10_customer_apply.py", label="대출 신청하러 가기 →")

    elif app["status"] == STATUS_PENDING:
        cust_header("심사 결과 안내", f'{app["applied_at"]:%Y.%m.%d %H:%M} 접수')
        dependents = "없음" if app["dependents"] is None else f'{app["dependents"]}명'
        income = "없음" if app["monthly_income"] is None else f'${app["monthly_income"]:,.0f}'
        with st.container(border=True, key="card_waiting"):
            html(
                f"""
                <div class="waiting">
                    <div class="h">심사가 진행 중이에요</div>
                    <div class="d">담당 심사역이 신청 정보를 검토하고 있어요. 결과가 확정되면 이 화면에서 바로 확인할 수 있어요.</div>
                    <div class="summary">
                        <div><div class="l">이름</div><div class="v">{app["masked_name"]}</div></div>
                        <div><div class="l">나이</div><div class="v">{app["age"]}세</div></div>
                        <div><div class="l">부양가족 수</div><div class="v">{dependents}</div></div>
                        <div><div class="l">월소득</div><div class="v">{income}</div></div>
                    </div>
                </div>
                """
            )

        @st.fragment(run_every=5)
        def watch_status(app_id: str) -> None:
            """심사가 끝나면 화면 전체를 다시 그려 결과를 보여준다 (5초마다 확인, 피그마에 새로고침 버튼 없음)."""
            latest = get_application(app_id)
            if latest is not None and latest["status"] != STATUS_PENDING:
                st.rerun()

        watch_status(app["id"])

    else:
        res = app["predict"]
        approved = res["approval_status"] == "APPROVED"
        tone = TONE[res["risk_level"]]
        bands = GRADE_BANDS
        band = next((b for b in bands if b["grade"] == res["risk_grade"]), None)
        if band and band is bands[-1] and len(bands) > 1:
            band_text = f'{bands[-2]["min_score"]}점 미만'
        else:
            band_text = f'{band["min_score"]}점 이상' if band else ""
        grades = "~".join([bands[0]["grade"], bands[-1]["grade"]]) if bands else "A~E"

        with st.container(key="back_link"):
            st.page_link("pages/10_customer_apply.py", label="← 대출 신청")
        cust_header("심사 결과 안내", f'{app["decided_at"]:%Y.%m.%d %H:%M} 확정 · 담당 심사역 확인 완료')
        chip = ('<span class="pill green">● 이번 신청 결과: 승인</span>' if approved
                else '<span class="pill red">● 이번 신청 결과: 승인 어려움</span>')
        title = "대출이 승인됐어요" if approved else "이번에는 대출이 어렵습니다"
        html(
            f"""
            <div class="hero2{' approved' if approved else ''}">
                {chip}
                <div class="h">{title}</div>
                <div class="tiles">
                    <div class="tile"><div class="l">신용 점수</div>
                        <div class="big">{res["credit_score"]}<small>/ 1000점</small></div>
                        <div class="bar"><span style="width:{res["credit_score"] / 10:.1f}%;background:var(--color-risk-{tone})"></span></div></div>
                    <div class="tile"><div class="l">신용 등급</div>
                        <div class="g"><div class="grade-badge" style="background:var(--risk-{tone}-bg);border-color:var(--color-risk-{tone});color:var(--risk-{tone}-text)">{res["risk_grade"]}</div>
                        <div><div class="t">{RISK_STYLE[res["risk_level"]][0]}</div>
                             <div class="s">{grades} 중 {res["risk_grade"]}등급 · {band_text}</div></div></div></div>
                </div>
            </div>
            """
        )
        with st.container(border=True, key="card_inquiry"):
            html(
                """
                <div class="inquiry">
                    <div class="t">결과에 대해 문의하고 싶으신가요?</div>
                    <div class="d">담당 심사역이 결과와 주요 사유를 설명해 드려요.</div>
                    <div class="c"><b>전화</b>고객센터 0000-0000<br><b>앱</b>유초은행 앱 &gt; [문의하기]</div>
                </div>
                """
            )

    banner(icon=False)
