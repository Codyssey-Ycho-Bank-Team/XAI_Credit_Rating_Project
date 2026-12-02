"""MLops 03 통계 검증 (과제 탭 '통계 검증'): GET /anova → ANOVA 결과 표(F, p, η²), 그룹별 평균 AUC, Tukey HSD 표

유의성 판정은 API가 만든 값을 그대로 표시한다. 해석 문장(interpretation)은 리포트용이라 화면에는 넣지 않는다 (피그마).
"""

import streamlit as st

from api_client import get, show_error
from common import html, header, mlops_sidebar, setup

setup("통계 검증")
mlops_sidebar(2)
header("통계 검증")

GROUP_KR = {   # 평균 AUC 막대 이름
    "traditional": "전통 Only", "alternative": "대안 Only", "combined": "통합",
    "logistic_regression": "Logistic Reg.", "xgboost": "XGBoost", "lightgbm": "LightGBM",
}
SHORT_KR = {   # Tukey 비교 이름 (피그마: 통합 vs 전통 Only, XGB vs LR)
    "traditional": "전통 Only", "alternative": "대안 Only", "combined": "통합",
    "logistic_regression": "LR", "xgboost": "XGB", "lightgbm": "LGBM",
}
TESTS = [  # (응답 키, 제목) 피그마 순서
    ("test_1_feature_group", "검증 1 · 피처 그룹별 비교 (대안 데이터 효용성)"),
    ("test_2_algorithm", "검증 2 · 알고리즘별 비교 (최적 알고리즘 선정)"),
]
ANOVA_COLS = "1fr 1fr 1fr 1.6fr"     # F · p · η² · 유의성
TUKEY_COLS = "1.9fr 1fr 1fr 1.2fr"   # 비교 · 평균 차이 · p_adj · 유의


def p_text(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def table(cols: str, head: list[str], rows: list[list[str]]) -> str:
    """피그마 표: 회색 머리줄 + 아래 줄선 행 (값은 Mono)."""
    h = "".join(f"<div>{x}</div>" for x in head)
    body = "".join(
        f'<div class="tbl-row stat" style="grid-template-columns:{cols}">' + "".join(f"<div>{c}</div>" for c in r) + "</div>"
        for r in rows
    )
    return f'<div><div class="tbl-head" style="grid-template-columns:{cols}">{h}</div>{body}</div>'


def sig_chip(significant: bool, text_yes: str) -> str:
    return f'<span class="pill tint">{text_yes}</span>' if significant else '<span class="pill gray">유의하지 않음</span>'


def tukey_row(r: dict, means: dict) -> list[str]:
    """평균이 높은 쪽을 앞에 두고 평균 차이를 양수로 보여준다 (피그마: 통합 vs 전통 Only +0.0089)."""
    a, b = (x.strip() for x in r["comparison"].split(" vs "))
    if means.get(b, 0) > means.get(a, 0):
        a, b = b, a
    diff = means[a] - means[b] if a in means and b in means else abs(r["mean_diff"])
    return [f"{SHORT_KR.get(a, a)} vs {SHORT_KR.get(b, b)}", f'<span class="mono">{diff:+.4f}</span>',
            f'<span class="mono">{p_text(r["p_adj"])}</span>', sig_chip(r["significant"], "유의")]


result = get("/anova")
if result is None:
    show_error("retry_anova")
    st.stop()

for key, title in TESTS:
    t = result[key]
    means = t["group_means"]
    with st.container(border=True, key=f"card_{key}"):
        html(f'<div class="card-title">{title}</div>')
        left, right = st.columns(2)

        with left:
            anova_row = [
                f'<b class="mono">{t["f_statistic"]:.1f}</b>',
                f'<span class="mono">{p_text(t["p_value"])}</span>',
                f'<span class="mono">{t["effect_size_eta_squared"]:.2f}</span>',
                sig_chip(t["is_significant"], "p < 0.05 유의"),
            ]
            lo, hi = min(means.values()), max(means.values())
            bar_min = lo - (hi - lo) * 1.5 - 0.005   # 차이가 보이도록 막대 시작값을 최솟값 조금 아래로
            bars = "".join(
                f'<div class="mean-row"><div class="n">{GROUP_KR.get(name, name)}</div>'
                f'<div class="track"><span style="width:{(v - bar_min) / (hi - bar_min) * 80:.0f}%"></span>'
                f'<b class="v">{v:.4f}</b></div></div>'
                for name, v in means.items()
            )
            html('<div class="stack s16">' + table(ANOVA_COLS, ["F", "p", "η²", "유의성"], [anova_row]) + f"<div>{bars}</div></div>")

        with right:
            if t["post_hoc_tukey"]:
                tukey = table(TUKEY_COLS, ["Tukey HSD 비교", "평균 차이", "p_adj", ""], [tukey_row(r, means) for r in t["post_hoc_tukey"]])
            else:
                tukey = '<div class="note-gray">p ≥ 0.05라 사후 검정(Tukey HSD)을 하지 않았습니다.</div>'
            html(tukey)
