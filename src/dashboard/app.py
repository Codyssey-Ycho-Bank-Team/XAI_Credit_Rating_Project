"""유초은행 XAI 대안신용평가 · 공통 — 역할 선택 (앱 진입점)

실행: cd src/dashboard && streamlit run app.py   (API 주소는 환경 변수 API_BASE_URL, 기본 http://localhost:8000)
     docker-compose up                           (API·MLflow와 함께, localhost:8501)
역할을 고르고 [선택]을 누르면 그 역할의 첫 화면이 새 탭으로 열립니다 (교육용이라 인증 없음).
역할 선택 화면은 그대로 남아서, 고객 창과 심사역 창을 나란히 열어 둘 수 있습니다 (시연 영상용).
신청 건은 API(SQLite)에 저장되므로 탭이 달라도 같은 신청을 봅니다.
"""

import streamlit as st

from common import banner, html, setup

setup("역할 선택", sidebar=False, max_width=640)   # 피그마: 가운데 카드 560px

ROLES = [  # (이름, 설명, 역할 코드)
    ("신용평가자 (심사역)", "대출 심사 실행, 결과와 거절 사유 확인", "reviewer"),
    ("피평가자 (대출 신청 고객)", "대출 신청, 심사 결과 확인", "customer"),
    ("MLOps 엔지니어", "모델 성능·공정성·통계 검증 확인", "mlops"),
]
FIRST_PAGE_URL = {   # 역할별 첫 화면 주소. Streamlit은 pages/ 파일 이름에서 앞 번호와 .py를 뺀 이름을 주소로 쓴다
    "reviewer": "queue",              # pages/01_queue.py
    "customer": "customer_apply",     # pages/10_customer_apply.py
    "mlops": "mlops_performance",     # pages/20_mlops_performance.py
}

st.markdown(
    """
<style>
[data-testid="stMain"] div.st-key-card_login { padding: 40px !important; gap: 20px !important; }
.st-key-card_login [data-testid="stVerticalBlock"] { gap: 20px; }
.st-key-card_login .login-head { text-align: center; }
.st-key-card_login .login-head .bt { font-size: 17px; line-height: 24px; font-weight: 700; color: var(--color-text-heading); }
.st-key-card_login .login-head .login-desc { margin-top: 20px; font-size: 14px; line-height: 22px; color: var(--color-text-secondary); }
</style>
""",
    unsafe_allow_html=True,
)

html('<div style="height:178px"></div>')   # 카드 윗선 y=226 (피그마)
with st.container(border=True, key="card_login"):
    html(
        """
        <div class="login-head">
            <div class="bt">유초은행 XAI 대안신용평가</div>
            <div class="login-desc">역할을 고르면 그 역할에 필요한 메뉴만 열려요.</div>
        </div>
        """
    )
    with st.container(key="radio_card_role"):
        idx = st.radio(
            "역할",
            list(range(len(ROLES))),
            format_func=lambda i: ROLES[i][0],
            captions=[r[1] for r in ROLES],
            label_visibility="collapsed",
        )
    st.link_button("선택", FIRST_PAGE_URL[ROLES[idx][2]], type="primary", width="stretch")   # 새 탭으로 연다
html('<div style="height:29px"></div>')   # 면책 문구 y=759 (카드 아래 69px)
banner(icon=False)
