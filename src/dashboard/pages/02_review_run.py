"""심사역 02 심사 실행 (과제 탭 '고객 심사'의 입력 폼). 대기 목록의 [심사하기]로 들어온다 (?app=신청번호).

고객이 신청서에 쓴 나이·월소득·부양가족 수는 그대로 보여주고(수정 불가), 나머지 금융 정보와 대안 데이터는 심사역이 입력한다.
[심사 실행] -> POST /predict, POST /explain (버튼을 누를 때만 호출) -> 결과를 신청 건에 저장 -> 03 심사 결과로 이동.
입력 위젯을 바꾸면 화면만 다시 그려지고 API는 부르지 않는다 (슬라이더 값을 라벨 오른쪽에 바로 보여주려고 st.form을 쓰지 않음).
"""

import streamlit as st

from api_client import EXPLAIN_TIMEOUT, SPINNER_TEXT, call_api, health
from common import REVIEWER_NAME, empty, header, html, setup, sidebar
from store import STATUS_PENDING, get_application, save_review

setup("심사 실행")
sidebar(0)   # 메뉴에 없는 화면 -> '심사 대기 목록'을 켠다
header("심사 실행")

ss = st.session_state
LATE_COLS = ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfTimes90DaysLate"]
DEFAULT = {   # 심사역이 입력하는 항목의 초기값
    "DebtRatio": 0.62, "RevolvingUtilizationOfUnsecuredLines": 0.71,
    "NumberOfOpenCreditLinesAndLoans": 3, "NumberRealEstateLoansOrLines": 0,
    "NumberOfTime30-59DaysPastDueNotWorse": 1, "NumberOfTime60-89DaysPastDueNotWorse": 0, "NumberOfTimes90DaysLate": 0,
    "telecom_payment_rate": 0.78, "utility_payment_rate": 0.85, "spending_consistency": 54,
    "regular_payment_count": 4, "app_login_frequency": 9,
}

st.markdown(
    """
<style>
[data-testid="stMain"] div.st-key-card_run { gap: 20px; }
div[class*="st-key-card_run"] [data-testid="stHorizontalBlock"] { gap: 16px; }
/* 피그마 Slider Field: 라벨 왼쪽, 값 오른쪽 (굵은 Mono). 손잡이 위 값은 숨긴다 */
.sl-head { display: flex; justify-content: space-between; align-items: baseline; font-size: 13px; color: var(--color-text-secondary); }
.sl-head b { font-family: var(--font-mono); font-size: 14px; font-weight: 600; color: var(--color-text-heading); }
div[class*="st-key-alt_"] [data-testid="stSliderThumbValue"] { display: none !important; }
div[class*="st-key-alt_"] [data-testid="stSlider"] [role="group"] > div { padding: 6px 0 4px !important; }
div[class*="st-key-alt_"] { gap: 8px !important; }
div[class*="st-key-late_block"] { gap: 8px !important; }
.applicant { display: flex; background: var(--color-bg-subtle); border-radius: var(--radius-md); padding: 14px 20px; }
.applicant > div { flex: 1; }
.applicant .l { font-size: 12px; line-height: 1.45; color: var(--color-text-muted); }
.applicant .v { font-size: 14px; line-height: 1.55; color: var(--color-text-body); margin-top: 4px; }
/* 고객 입력 칸(수정 불가): 피그마 회색 칸 */
div[class*="st-key-card_run"] [data-testid="stNumberInputContainer"]:has(input:disabled) { background: #e3e7ee !important; }
div[class*="st-key-card_run"] input:disabled { -webkit-text-fill-color: var(--color-text-secondary) !important; }
.late-lbl { font-size: 13px; font-weight: 600; color: var(--color-text-secondary); }
div[class*="st-key-late_none"] { gap: 16px !important; }
div[class*="st-key-run_submit"] button { width: 240px !important; }
</style>
""",
    unsafe_allow_html=True,
)

app_id = st.query_params.get("app") or ss.get("review_app")
app = get_application(app_id)

if app is None:
    with st.container(border=True, key="card_run_empty"):
        html('<div class="card-title">고객 정보 입력</div>' + empty("심사할 신청을 고르지 않았습니다. 심사 대기 목록에서 [심사하기]를 누르세요."))
        st.page_link("pages/01_queue.py", label="심사 대기 목록으로 →")
    st.stop()

ss["review_app"] = app["id"]
if app["status"] != STATUS_PENDING:
    st.info(f"이미 심사한 신청입니다 ({app['status']} · {app['predict']['risk_grade']}등급).")
    st.page_link("pages/03_review_result.py", label="심사 결과 보기 →")
    st.stop()

server_ok = health() is not None

with st.container(border=True, key="card_run"):
    html(
        f"""
        <div class="stack s16">
            <div class="card-title">고객 정보 입력</div>
            <div class="applicant">
                <div><div class="l">신청번호</div><div class="v">{app["id"]}</div></div>
                <div><div class="l">고객 이름</div><div class="v">{app["masked_name"]}</div></div>
                <div><div class="l">신청 일시</div><div class="v">{app["applied_at"]:%Y.%m.%d %H:%M}</div></div>
            </div>
        </div>
        """
    )
    if not server_ok:
        st.warning("API 서버에 연결되지 않아 심사를 실행할 수 없습니다.")

    html('<div class="sec-lbl">금융 정보</div>')
    c = st.columns(5)
    c[0].number_input("나이 · 고객 입력", value=app["age"], disabled=True)
    c[1].number_input("월소득 ($) · 고객 입력", value=app["monthly_income"], disabled=True, placeholder="없음", format="%.0f")
    c[2].number_input("부양가족 수 · 고객 입력", value=app["dependents"], disabled=True, placeholder="없음")
    debt = c[3].number_input("소득 대비 부채 비율 (0.62=62%)", min_value=0.0, value=DEFAULT["DebtRatio"], step=0.01, format="%.2f")
    revolving = c[4].number_input("신용한도 사용률 (0.71=71%)", min_value=0.0,
                                  value=DEFAULT["RevolvingUtilizationOfUnsecuredLines"], step=0.01, format="%.2f")
    c = st.columns(5)
    open_lines = c[0].number_input("보유 대출·신용한도 수", min_value=0, value=DEFAULT["NumberOfOpenCreditLinesAndLoans"], step=1)
    real_estate = c[1].number_input("부동산 담보대출 수", min_value=0, value=DEFAULT["NumberRealEstateLoansOrLines"], step=1)
    late = [col.number_input(lbl, min_value=0, value=DEFAULT[key], step=1)
            for col, lbl, key in zip(c[2:], ["30–59일 연체 횟수", "60–89일 연체 횟수", "90일 이상 연체 횟수"], LATE_COLS)]

    with st.container(key="late_block"):
        html('<div class="late-lbl">기록 없음 · 체크한 연체 항목은 빈 값으로 보내요</div>')
        with st.container(key="late_none", horizontal=True):
            late_none = [st.checkbox(lbl, key=f"none_{i}") for i, lbl in enumerate(["30–59일 연체", "60–89일 연체", "90일 이상 연체"])]

    html('<div class="sec-lbl">대안 데이터</div>')

    def slider(col, key: str, label: str, lo, hi, step=None):
        """피그마 Slider Field: 라벨 줄 오른쪽에 현재 값. 값은 위젯 상태(session_state)에서 읽는다."""
        value = ss.get(key, DEFAULT[key])
        with col, st.container(key=f"alt_{key}"):
            html(f'<div class="sl-head"><span>{label}</span><b>{value:.2f}</b></div>' if isinstance(value, float)
                 else f'<div class="sl-head"><span>{label}</span><b>{value}</b></div>')
            return st.slider(label, lo, hi, DEFAULT[key], step, key=key, label_visibility="collapsed")

    left, _, right = st.columns([390, 266, 390])   # 피그마: 두 칸 (390px)
    telecom = slider(left, "telecom_payment_rate", "통신비 정상납부율 (0~1)", 0.0, 1.0, 0.01)
    utility = slider(right, "utility_payment_rate", "공과금 정상납부율 (0~1)", 0.0, 1.0, 0.01)
    spending = slider(left, "spending_consistency", "소비 일관성 점수 (0~100)", 0, 100)
    regular = slider(right, "regular_payment_count", "정기 결제 건수 (0~20)", 0, 20)
    login = slider(left, "app_login_frequency", "금융앱 월 접속 횟수 (0~30)", 0, 30)

    with st.container(key="run_submit"):
        submitted = st.button("심사 실행", type="primary", disabled=not server_ok)

if submitted:
    customer = {
        "age": app["age"], "MonthlyIncome": app["monthly_income"], "NumberOfDependents": app["dependents"],
        "DebtRatio": debt, "RevolvingUtilizationOfUnsecuredLines": revolving,
        "NumberOfOpenCreditLinesAndLoans": open_lines, "NumberRealEstateLoansOrLines": real_estate,
        **{col: (None if none else value) for col, value, none in zip(LATE_COLS, late, late_none)},
        "telecom_payment_rate": telecom, "utility_payment_rate": utility, "spending_consistency": spending,
        "regular_payment_count": regular, "app_login_frequency": login,
    }
    with st.spinner(SPINNER_TEXT):
        predict = call_api("POST", "/predict", customer)
        explain = call_api("POST", "/explain", customer, timeout=EXPLAIN_TIMEOUT) if predict else None
    if predict is None or explain is None:
        st.error("FastAPI 서버와의 통신에 실패했습니다.")
    else:
        save_review(app["id"], customer, predict, explain, REVIEWER_NAME)
        st.switch_page("pages/03_review_result.py")
