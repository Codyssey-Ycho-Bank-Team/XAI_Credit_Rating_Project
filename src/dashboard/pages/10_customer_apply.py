"""피평가자(고객) 01 대출 신청. 신청서를 내면 신청 건(store)이 만들어져 심사역 대기 목록에 올라가고, 결과 안내로 이동한다.

고객이 직접 아는 값(나이·월소득·부양가족 수)만 받는다. 나머지 금융 정보와 대안 데이터는 심사역이 입력한다.
월소득은 모델이 학습한 Give Me Some Credit 원본 단위(미국 달러)로 받는다.
"""

import streamlit as st

from common import banner, cust_body, cust_header, customer_nav, html, setup
from store import create_application, get_application

setup("대출 신청", sidebar=False, max_width=1440)

ss = st.session_state
mine = get_application(ss.get("my_app"))
customer_nav(0, mine["masked_name"] if mine else None)

st.markdown(
    """
<style>
div[class*="st-key-none_row"] { gap: 16px !important; align-items: center; }
.none-lbl { font-size: 13px; font-weight: 600; color: var(--color-text-secondary); }
</style>
""",
    unsafe_allow_html=True,
)

with cust_body():
    cust_header("대출 신청", "대출 심사에 필요한 기본 정보를 입력해 주세요.")

    with st.container(border=True, key="card_apply"):
        html('<div class="card-title">신청 정보</div>')
        c1, c2 = st.columns(2)
        name = c1.text_input("이름", placeholder="이름을 입력하세요")
        age = c2.number_input("나이", min_value=18, max_value=120, value=None, step=1, placeholder="예: 27")
        c1, c2 = st.columns(2)
        dependents = c1.number_input("부양가족 수", min_value=0, value=None, step=1, placeholder="예: 0")
        income = c2.number_input("월소득 ($)", min_value=0, value=None, step=100, placeholder="예: 2,800")
        with st.container(key="none_row", horizontal=True):
            html('<div class="none-lbl">해당 없음</div>')
            no_income = st.checkbox("월소득 없음")
            no_dependents = st.checkbox("부양가족 정보 없음")

    with st.container(key="apply_actions", horizontal=True):
        submit = st.button("신청서 제출", type="primary")

    if submit:
        missing = [label for label, value, skip in [("이름", name.strip(), False), ("나이", age, False),
                                                    ("부양가족 수", dependents, no_dependents), ("월소득", income, no_income)]
                   if not skip and value in (None, "")]
        if missing:
            st.error(f"{', '.join(missing)}을(를) 입력해 주세요. 없는 정보는 '해당 없음'에 체크하세요.")
        else:
            app = create_application(name, int(age), None if no_dependents else int(dependents),
                                     None if no_income else float(income))
            if app is None:
                st.error("FastAPI 서버와의 통신에 실패했습니다. 잠시 후 다시 제출해 주세요.")
            else:
                ss["my_app"] = app["id"]
                st.switch_page("pages/11_customer_result.py")

    banner(icon=False)
