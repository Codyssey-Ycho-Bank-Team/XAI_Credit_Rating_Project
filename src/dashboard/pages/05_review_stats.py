"""심사역 05 심사 통계. GET /metrics의 review_stats를 표시한다.

Test 고객을 신청 고객으로 보고 최종 모델로 심사한 결과다 (models/review_stats_v1.0.json,
python -X utf8 -m src.models.export_dashboard로 만든다). 파일이 없으면 빈 상태를 보여준다.
"""

import streamlit as st

from api_client import get, show_error
from common import empty, header, html, setup, sidebar, stat_cards

setup("심사 통계")
sidebar(1)
header("심사 통계")

NAVY, TINT, RED = "var(--color-chart-primary)", "#9cb3cf", "var(--color-risk-high)"

st.markdown(
    """
<style>
.stats-note { font-size: 13px; color: var(--color-text-secondary); }
.hb2 { display: flex; align-items: center; gap: 12px; margin-bottom: 14px; font-size: 13px; color: var(--color-text-body); }
.hb2 .n { width: 140px; flex: 0 0 140px; }
.hb2 .t { flex: 1; height: 12px; }
.hb2 .t span { display: block; height: 12px; border-radius: 2px; min-width: 2px; }
.hb2 .v { width: 56px; flex: 0 0 56px; text-align: right; font-family: var(--font-mono); font-size: 12px; }
.gchart { display: flex; justify-content: space-around; align-items: flex-end; height: 220px; padding: 0 12px; }
.gchart .col { display: flex; flex-direction: column; align-items: center; width: 56px; }
.gchart .tot { font-family: var(--font-mono); font-size: 12px; color: var(--color-text-body); margin-bottom: 6px; }
.gchart .seg { width: 56px; }
.gnames { display: flex; justify-content: space-around; padding: 0 12px; margin-top: 8px; font-size: 13px; font-weight: 700; color: var(--color-text-heading); }
.gnames div { width: 56px; text-align: center; }
.legend2 { display: flex; gap: 16px; font-size: 12px; color: var(--color-text-secondary); }
.legend2 i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }
.effect { display: flex; align-items: baseline; gap: 8px; }
.effect b { font-size: 15px; color: var(--color-text-link); }
.effect span { font-size: 12px; color: var(--color-text-muted); }
</style>
""",
    unsafe_allow_html=True,
)


def pct(v, digits: int = 1) -> str:
    return "-" if v is None else f"{v * 100:.{digits}f}%"


def bar_rows(rows: list[tuple[str, float, str, str]], scale: float) -> str:
    """가로 막대 줄. rows = (이름, 값, 표시 문자열, 색). 막대 길이는 scale을 100%로."""
    return "".join(
        f'<div class="hb2"><div class="n">{name}</div><div class="t"><span style="width:{v / scale * 100 if scale else 0:.1f}%;'
        f'background:{color}"></span></div><div class="v">{text}</div></div>'
        for name, v, text, color in rows
    )


m = get("/metrics")
if m is None:
    show_error("retry_stats")
    st.stop()
if "review_stats" not in m:   # 키를 추가하기 전 API (예: 다시 빌드하지 않은 Docker 이미지)
    with st.container(border=True, key="card_old_api"):
        html('<div class="card-title">심사 통계</div>' + empty("API가 이전 버전이라 이 화면의 데이터(/metrics의 review_stats)가 없습니다. API를 다시 만들어 켜세요: <code>docker-compose up -d --build api</code>"))
    st.stop()
s = m.get("review_stats")   # 결과 파일이 없으면 None
if not s:
    with st.container(border=True, key="card_stats_empty"):
        html('<div class="card-title">심사 통계</div>'
             + empty("심사 통계 결과가 없습니다. 데이터가 있는 PC에서 <code>python -X utf8 -m src.models.export_dashboard</code>를 실행하세요."))
    st.stop()

html(f'<div class="stats-note">Test 고객 {s["n"]:,}명을 신청 고객으로 보고 최종 모델(기준 {s["threshold"]})로 계산했습니다.</div>')
near = s["near_threshold"]
stat_cards(
    [  # (라벨, 값, 칩, 톤, 보조 문구)
        ("전체 승인율", pct(s["approval_rate"]), None, None, f'거절 {pct(s["rejection_rate"])} · {s["rejected_count"]:,}명'),
        ("씬파일러 비율", pct(s["thin_filer_ratio"]), None, None, f'{s["thin_filer_count"]:,}명 / {s["n"]:,}명'),
        ("씬파일러 승인율", pct(s["thin_filer_approval_rate"]), None, None, f'일반 고객 {pct(s["normal_approval_rate"])}'),
        (f'기준({s["threshold"]}) 근처 고객', f'{near["count"]:,}명', None, None,
         f'부도 확률 {s["threshold"] - near["band"]:.2f}~{s["threshold"] + near["band"]:.2f} · {pct(near["ratio"])}'),
    ],
    cols=4,
)

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True, key="card_grades"):
        grades = s["grades"]
        peak = max((g["total"] for g in grades), default=0) or 1
        cols = "".join(
            f'<div class="col"><div class="tot">{g["total"]:,}</div>'
            f'<div class="seg" style="height:{g["normal"] / peak * 180:.0f}px;background:{TINT};border-radius:2px 2px 0 0"></div>'
            f'<div class="seg" style="height:{g["thin_filer"] / peak * 180:.0f}px;background:{NAVY}"></div></div>'
            for g in grades
        )
        names = "".join(f'<div>{g["grade"]}</div>' for g in grades)
        html(
            f"""
            <div class="stack s16">
                <div class="card-head"><div class="card-title">등급별 고객 수</div><div class="card-sub mono">{s["n"]:,}명</div></div>
                <div><div class="gchart">{cols}</div><div class="gnames">{names}</div></div>
                <div class="legend2"><span><i style="background:{NAVY}"></i>씬파일러</span><span><i style="background:{TINT}"></i>일반 고객</span></div>
            </div>
            """
        )
with c2:
    with st.container(border=True, key="card_reasons1"):
        reasons = s["top1_reasons"]
        top = max((r["share"] for r in reasons), default=0)
        rows = [(r["feature_name_kr"], r["share"], pct(r["share"]), TINT if r["feature"] == "other" else RED) for r in reasons]
        html(f'<div class="stack s16"><div class="card-head"><div class="card-title">거절 사유 1순위</div>'
             f'<div class="card-sub">거절 {s["rejected_count"]:,}명</div></div><div>{bar_rows(rows, top)}</div></div>')

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True, key="card_default"):
        d = s["approved_default_rate"]
        values = [d["all"] or 0, d["thin_filer"] or 0, d["normal"] or 0]
        rows = [("전체", values[0], pct(d["all"], 2), TINT), ("씬파일러", values[1], pct(d["thin_filer"], 2), NAVY),
                ("일반 고객", values[2], pct(d["normal"], 2), TINT)]
        html(f'<div class="stack s16"><div class="card-head"><div class="card-title">승인 고객의 실제 부도율</div>'
             f'<div class="card-sub">승인 {s["approved_count"]:,}명</div></div><div>{bar_rows(rows, max(values) or 1)}</div>'
             f'<div class="stats-note">전체 고객의 실제 부도율은 {pct(s["overall_default_rate"], 2)}입니다.</div></div>')
with c2:
    with st.container(border=True, key="card_alt_effect"):
        e = s["alt_data_effect"]
        rows = [("전통 변수만 쓴 모델", e["traditional_approval_rate"], pct(e["traditional_approval_rate"]), TINT),
                ("최종 모델", e["final_approval_rate"], pct(e["final_approval_rate"]), NAVY)]
        diff = (e["final_approval_rate"] - e["traditional_approval_rate"]) * 100
        html(f'<div class="stack s16"><div class="card-head"><div class="card-title">대안 데이터로 달라진 씬파일러 승인율</div>'
             f'<div class="card-sub">씬파일러 {e["thin_filer_count"]:,}명</div></div>'
             f'<div>{bar_rows(rows, max(e["traditional_approval_rate"], e["final_approval_rate"]) or 1)}</div>'
             f'<div class="effect"><b>{diff:+.1f}%p</b><span>승인 고객 부도율 {pct(e["traditional_approved_default_rate"], 2)} → '
             f'{pct(e["final_approved_default_rate"], 2)}</span></div></div>')
