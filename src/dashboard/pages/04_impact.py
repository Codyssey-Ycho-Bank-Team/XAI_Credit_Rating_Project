"""심사역 04 전체 항목별 영향도 (과제 탭 'XAI 분석'의 전역 해석: SHAP Summary Plot, Dependence Plot).

GET /explain/global을 표시한다. 변수별 평균 |SHAP| 표는 models/shap_global_v1.0.json에서 나오고
(python -X utf8 -m src.models.export_dashboard), 그림은 학습 때 만든 docs/ 그림을 API가 보내 준다.
Dependence Plot의 순위·변수 이름·색 변수도 API가 결과 파일에서 읽어 그림과 짝지어 보내 준다.
"""

import streamlit as st

from api_client import b64_to_image, get, show_error
from common import empty, header, html, setup, sidebar

setup("전체 항목별 영향도")
sidebar(2)
header("전체 항목별 영향도")

DIRECTION = {"up": "위험 ↑", "down": "위험 ↓", None: "-"}
BAR_COLOR = {"alternative": "var(--color-chart-primary)", "traditional": "#9cb3cf"}   # 대안 = 남색, 전통 = color/chart/tint-1

st.markdown(
    """
<style>
.imp-legend { display: flex; gap: 16px; font-size: 12px; color: var(--color-text-secondary); }
.imp-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }
.imp-row { display: flex; align-items: center; gap: 10px; padding: 3px 0; }
.imp-row .n { width: 160px; flex: 0 0 160px; font-size: 13px; line-height: 1.55; color: var(--color-text-body); }
.imp-row .track { width: 230px; flex: 0 0 230px; height: 10px; }
.imp-row .track span { display: block; height: 10px; border-radius: 2px; min-width: 1px; }
.imp-row .d { width: 52px; flex: 0 0 52px; text-align: center; font-size: 12px; color: var(--color-text-secondary); }
.imp-row .p { width: 40px; flex: 0 0 40px; text-align: right; font-family: var(--font-mono); font-size: 12px; color: var(--color-text-body); }
.imp-row.head .n, .imp-row.head .track, .imp-row.head .p { font-family: var(--font-sans); font-size: 12px; color: var(--color-text-secondary); height: auto; }
.dep-cap { font-size: 13px; color: var(--color-text-secondary); }
.imp-note { background: var(--color-bg-subtle); border-radius: var(--radius-md); padding: 10px 14px; font-size: 13px; line-height: 1.55; color: var(--color-text-secondary); }
.imp-note b { color: var(--color-text-heading); margin-right: 6px; }
</style>
""",
    unsafe_allow_html=True,
)

g = get("/explain/global")
if g is None:   # 서버 연결 실패, 또는 결과 파일이 없어 API가 503을 돌려줌
    show_error("retry_impact")
    st.stop()
m = get("/metrics")   # '해석 주의' 안내의 씬파일러 AUC 향상(uplift). 실패하면 그 숫자만 빼고 그린다

left, right = st.columns([560, 516])

with left:
    with st.container(border=True, key="card_importance"):
        rows = g["importance"]
        meta = f'Test {g["sample_size"]:,}명 · 최종 모델' if g.get("sample_size") else "최종 모델"
        head = (f'<div class="card-head"><div class="card-title">변수 {len(rows) or 22}개 평균 영향력</div>'
                f'<div class="card-sub">{meta}</div></div>')
        if not rows:
            html(head + empty("변수별 평균 영향력 결과가 없습니다. 데이터가 있는 PC에서 "
                              "<code>python -X utf8 -m src.models.export_dashboard</code>를 실행하세요."))
        else:
            share = g["group_share"]
            # 비중(SHAP)이 크다고 그만큼 성능을 올린 것은 아니다. 대안 변수는 전통 변수의 정보와 겹쳐 비중이 부풀려질 수 있어서
            # (notebooks/08_shap_global.py [원인]·[결론] 2), 실제 효과인 씬파일러 AUC 향상(uplift)을 같이 보여 준다
            uplift = m.get("thin_filer_auc_uplift") if m else None
            effect = f" 대안 변수 효과: 씬파일러 AUC {uplift:+.3f}" if uplift is not None else ""
            note = f'<div class="imp-note"><b>해석 주의</b>비중은 모델이 많이 쓴 정도예요 (성능 기여와 다름).{effect}</div>'
            top = max(r["share"] for r in rows) or 1
            body = "".join(
                f'<div class="imp-row"><div class="n">{r["feature_name_kr"]}</div>'
                f'<div class="track"><span style="width:{r["share"] / top * 100:.1f}%;background:{BAR_COLOR[r["group"]]}"></span></div>'
                f'<div class="d">{DIRECTION.get(r["direction"], "-")}</div><div class="p">{r["share"] * 100:.1f}%</div></div>'
                for r in rows
            )
            html(
                f"""
                <div class="stack" style="gap:12px">
                    {head}
                    <div class="imp-legend">
                        <span><i style="background:{BAR_COLOR['alternative']}"></i>대안 변수 {share['alternative'] * 100:.1f}%</span>
                        <span><i style="background:{BAR_COLOR['traditional']}"></i>전통 변수 {share['traditional'] * 100:.1f}%</span>
                    </div>
                    {note}
                    <div>
                        <div class="imp-row head"><div class="n">변수</div><div class="track">평균 |SHAP|</div>
                            <div class="d">값↑이면</div><div class="p">비중</div></div>
                        {body}
                    </div>
                </div>
                """
            )

with right:
    with st.container(border=True, key="card_summary"):
        html('<div class="card-head"><div class="card-title">SHAP Summary Plot</div><div class="card-sub">상위 15개 · 점 = 고객 1명</div></div>')
        if g.get("summary_plot"):
            st.image(b64_to_image(g["summary_plot"]), width="stretch")
        else:
            html(empty("Summary Plot 그림이 없습니다 (notebooks/08_shap_global.py 실행 필요)."))

    with st.container(border=True, key="card_dependence"):
        html('<div class="card-head"><div class="card-title">Dependence Plot · 1·2위</div>'
             '<div class="card-sub">가로 = 원래 값, 색 = 함께 작용한 변수</div></div>')
        plots = [d for d in g.get("dependence", []) if d.get("image")]   # 1위, 2위 순서
        if not plots:
            html(empty("Dependence Plot 그림이 없습니다 (notebooks/08_shap_global.py 실행 필요)."))
        else:
            cols = st.columns(len(plots))
            for col, d in zip(cols, plots):
                color = f' · 색 = {d["color_feature_kr"]}' if d.get("color_feature_kr") else ""
                with col:
                    st.image(b64_to_image(d["image"]), width="stretch")
                    html(f'<div class="dep-cap">{d["rank"]}위 {d["feature_name_kr"]}{color}</div>')
