"""심사역 03 심사 결과 (과제 탭 '고객 심사'의 결과 + 'XAI 분석'의 거절 사유 Top 5·개별 Waterfall Plot).

02 심사 실행에서 API가 계산해 신청 건에 저장한 결과(GET /applications/{신청번호})를 표시만 한다. 그림은 API가 그린 base64 PNG.
"""

from html import escape

import streamlit as st

from api_client import b64_to_image
from common import GRADE_BANDS, RISK_STYLE, empty, header, html, setup, sidebar
from store import STATUS_PENDING, get_application

setup("심사 결과")
sidebar(0)   # 메뉴에 없는 화면 -> '심사 대기 목록'을 켠다
header("심사 결과")

TONE = {"LOW": "low", "MEDIUM": "mid", "HIGH": "high"}   # risk_level -> 토큰 이름 (--risk-high-bg 등)
TOP_K = 5   # API가 돌려주는 사유 최대 개수 (src/explainer/reasons.py TOP_K와 같게 유지)

st.markdown(
    """
<style>
.res-row { display: flex; gap: 16px; align-items: stretch; }
.res-row .reject { flex: 0 0 280px; box-sizing: border-box; }
.res-row .grade-box { flex: 0 0 226px; box-sizing: border-box; }
.res-row .score { flex: 0 0 300px; display: flex; flex-direction: column; gap: 8px; padding-top: 8px; }
.res-row .prob { flex: 1; display: flex; flex-direction: column; align-items: center; gap: 8px; padding-top: 8px; }
.res-row .lbl { font-size: 13px; line-height: 1.55; color: var(--color-text-muted); }
.res-row .big { font-family: var(--font-mono); font-size: 38px; line-height: 1.1; font-weight: 600; color: var(--color-text-heading); }
.res-row .big small { font-family: var(--font-sans); font-size: 14px; font-weight: 400; color: var(--color-text-muted); margin-left: 6px; }
.band-text { font-size: 13px; font-weight: 600; color: var(--color-text-secondary); }
.wf-legend { display: flex; gap: 16px; font-size: 12px; color: var(--color-text-secondary); }
.wf-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }
</style>
""",
    unsafe_allow_html=True,
)

app_id = st.query_params.get("app") or st.session_state.get("review_app")
app = get_application(app_id)
if app is None or app["status"] == STATUS_PENDING:
    with st.container(border=True, key="card_result_empty"):
        html('<div class="card-title">심사 결과</div>' + empty("표시할 심사 결과가 없습니다. 심사 대기 목록에서 신청을 골라 심사를 실행하세요."))
        st.page_link("pages/01_queue.py", label="심사 대기 목록으로 →")
    st.stop()

st.session_state["review_app"] = app["id"]
res, exp = app["predict"], app["explain"]
approved = res["approval_status"] == "APPROVED"
level_kr = RISK_STYLE[res["risk_level"]][0]
tone = TONE[res["risk_level"]]
score = res["credit_score"]

html(
    f'<div class="target"><b>심사 대상</b><span class="mono">신청번호 {app["id"]} · {escape(app["name"])} · 나이 {app["age"]} · '
    f'신용 점수 {score} · 등급 {res["risk_grade"]} · {res["approval_status"]}</span></div>'
)

# ---- 심사 결과 카드 ---------------------------------------------------------
bands = GRADE_BANDS
band_text = " · ".join(
    f'{b["grade"]} {b["min_score"]}점 이상' if i < len(bands) - 1 else f'{b["grade"]} {bands[i - 1]["min_score"]}점 미만 (거절 구간)'
    for i, b in enumerate(bands)
)
with st.container(border=True, key="card_decision"):
    html(
        f"""
        <div class="stack">
            <div class="res-row">
                <div class="reject{' approved' if approved else ''}">
                    <div class="lbl">승인 여부</div>
                    <div class="val">{"APPROVED · 승인" if approved else "REJECTED · 거절"}</div>
                </div>
                <div class="grade-box">
                    <div class="grade-badge" style="background:var(--risk-{tone}-bg);border-color:var(--color-risk-{tone});color:var(--risk-{tone}-text)">{res["risk_grade"]}</div>
                    <div><div class="lbl">리스크 등급</div><div class="val">{res["risk_grade"]} · {level_kr}</div></div>
                </div>
                <div class="score">
                    <div class="lbl">신용 점수</div>
                    <div class="big">{score}<small>/ 1000</small></div>
                    <div class="bar"><span style="width:{score / 10:.1f}%"></span></div>
                </div>
                <div class="prob" title="부도 확률이 {res["threshold"]:.2f} 이상이면 거절">
                    <div class="lbl">부도 확률</div>
                    <div class="big">{res["default_probability"] * 100:.1f}%</div>
                </div>
            </div>
            <div class="band-text">{band_text}</div>
        </div>
        """
    )

# ---- 거절 사유 Top 5 · 개별 Waterfall Plot -----------------------------------
# 피그마는 620:456. Waterfall 그림(원본 폭 약 1200px)이 456px 칸에서 글자가 너무 작아져 Waterfall 칸을 넓혔다
left, right = st.columns([420, 656])
with left:
    with st.container(border=True, key="card_top5"):
        reasons = exp["rejection_reasons"]
        title = "점수를 낮춘 요인 Top 5" if approved else "거절 사유 Top 5"
        if not reasons:
            html(f'<div class="card-title">{title}</div>' + empty("점수를 낮춘 요인이 없습니다."))
        else:
            # 부도 위험을 올린 변수가 5개보다 적으면 있는 만큼만 나온다 (승인을 도운 변수로 채우지 않는다). 그 개수를 알려 준다
            note = ""
            if len(reasons) < TOP_K:
                what = "점수를 낮춘 요인이" if approved else "거절 사유가"
                note = (f'<div class="card-sub" style="margin-top:4px;white-space:normal">'
                        f'이 고객은 {what} {len(reasons)}개뿐이에요</div>')
            biggest = max(abs(r["shap_contribution"]) for r in reasons) or 1
            items = "".join(
                f"""
                <div class="reason">
                    <div class="no">{r["rank"]}</div>
                    <div class="body">
                        <div class="row"><span class="t">{r["feature_name_kr"]}</span>
                            <span><span class="ref">{r["current_value_text"]} / {r["reference_value_text"]}</span>
                            <span class="c">{r["shap_contribution"]:+.2f}</span></span></div>
                        <div class="rbar"><span style="width:{abs(r["shap_contribution"]) / biggest * 100:.0f}%"></span></div>
                        <div class="d">{r["explanation"]}</div>
                    </div>
                </div>
                """
                for r in reasons
            )
            html(f'<div class="stack s16"><div><div class="card-title">{title}</div>{note}</div>'
                 f'<div class="reasons">{items}</div></div>')

with right:
    with st.container(border=True, key="card_wf"):
        html('<div class="card-title">개별 고객 Waterfall Plot</div>')
        st.image(b64_to_image(exp["waterfall_plot"]), width="stretch")
        html('<div class="wf-legend"><span><i style="background:var(--color-risk-high)"></i>거절 방향</span>'
             '<span><i style="background:var(--color-risk-low)"></i>승인 방향</span></div>')
