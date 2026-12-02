"""MLops 02 공정성 (과제 탭 '공정성'): GET /fairness, GET /fairness/mitigation (보호 속성 전환)

집단별 승인율 막대 차트, DI Ratio·Equalized Odds, Mitigation 전/후 비교 차트(○ 보정 전 → ● 보정 후), 두 속성 요약.
기준 충족 여부(checks, is_fair, auc_drop_ok)는 API가 판정한 값을 그대로 표시한다.
"""

import streamlit as st

from api_client import get, show_error
from common import html, header, mlops_sidebar, setup, stat_cards

setup("공정성")
mlops_sidebar(1)
header("공정성")

ATTRS = {"성별": "gender", "연령대": "age_band"}
GROUP_KR = {"male": "남성", "female": "여성", "20-34": "20–34", "35-54": "35–54", "55+": "55+"}

st.markdown(
    """
<style>
.mit-legend { display: flex; gap: 16px; font-size: 12px; color: var(--color-text-secondary); }
.mit-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: -1px; box-sizing: border-box; }
.mit-row { display: flex; align-items: center; gap: 16px; padding: 14px 0; border-bottom: 1px solid var(--color-border-subtle); }
.mit-row .n { width: 72px; flex: 0 0 72px; font-size: 14px; font-weight: 600; color: var(--color-text-heading); }
.mit-row .dumbbell { flex: 1; position: relative; height: 12px; }
.mit-row .dumbbell .line { position: absolute; top: 5px; height: 2px; background: #c9d1dc; }
.mit-row .dumbbell .o, .mit-row .dumbbell .f { position: absolute; top: 0; width: 12px; height: 12px; margin-left: -6px; border-radius: 50%; box-sizing: border-box; }
.mit-row .dumbbell .o { border: 2px solid #5b6576; background: #fff; }
.mit-row .dumbbell .f { background: var(--color-chart-primary); }
.mit-row .v { font-family: var(--font-mono); font-size: 13px; color: var(--color-text-body); white-space: nowrap; }
</style>
""",
    unsafe_allow_html=True,
)

with st.container(key="attr_seg"):
    picked = st.segmented_control("보호 속성", list(ATTRS), default="연령대", label_visibility="collapsed")
attribute = ATTRS.get(picked or "연령대")

d = get("/fairness", attribute=attribute)
mit = get("/fairness/mitigation", attribute=attribute)
summary = {name: get("/fairness", attribute=attr) for name, attr in ATTRS.items()}
if d is None or mit is None or None in summary.values():
    show_error("retry_fairness")
    st.stop()


def chip(ok: bool):
    return ("● 충족", "green") if ok else ("● 기준 이탈", "red")


c = d["criteria"]
stat_cards(
    [  # (라벨, 값, 칩, 톤, 보조 문구)
        ("DI Ratio", f"{d['di_ratio']:.2f}", *chip(d["checks"]["di_ratio"]), f"기준 {c['di_min']} 이상 {c['di_max']} 이하"),
        ("Equalized Odds · TPR 차이", f"{d['equalized_odds_tpr_diff']:.2f}", *chip(d["checks"]["tpr_diff"]), f"기준 {c['eo_max_diff']:.2f} 이하"),
        ("Equalized Odds · FPR 차이", f"{d['equalized_odds_fpr_diff']:.2f}", *chip(d["checks"]["fpr_diff"]), f"기준 {c['eo_max_diff']:.2f} 이하"),
    ],
    cols=3,
)

left, right = st.columns(2)

with left:
    with st.container(border=True, key="card_group_rate"):
        rates = d["group_approval_rates"]
        cols = "".join(
            f'<div class="col"><div class="pct">{v * 100:.0f}%</div><div class="b" style="height:{v * 170:.0f}px"></div></div>'
            for v in rates.values()
        )
        names = "".join(f"<div>{GROUP_KR.get(n, n)}</div>" for n in rates)
        html(f'<div class="stack s16"><div class="card-title">집단별 승인율</div>'
             f'<div><div class="bar-cols">{cols}</div><div class="bar-names">{names}</div></div></div>')

with right:
    with st.container(border=True, key="card_mitigation"):
        b, a = mit["before"], mit["after"]

        def row(label: str, before: float, after: float, scale: float, text: str | None = None) -> str:
            """○ 보정 전 -> ● 보정 후 (가로 위치 = 값 / scale)."""
            x0, x1 = (min(v / scale, 1) * 100 for v in (before, after))
            lo, hi = min(x0, x1), max(x0, x1)
            return (f'<div class="mit-row"><div class="n">{label}</div><div class="dumbbell">'
                    f'<div class="line" style="left:{lo:.1f}%;width:{hi - lo:.1f}%"></div>'
                    f'<div class="o" style="left:{x0:.1f}%"></div><div class="f" style="left:{x1:.1f}%"></div></div>'
                    f'<div class="v">{text or f"{before:.2f} → {after:.2f}"}</div></div>')

        eo_scale = max(b["tpr_diff"], a["tpr_diff"], b["fpr_diff"], a["fpr_diff"], c["eo_max_diff"]) * 1.1
        drop = f'하락 {mit["auc_drop"]:.3f} · 기준 0.02 {"이내" if mit["auc_drop_ok"] else "초과"}'
        auc_lo = min(b["auc"], a["auc"]) - 0.02
        html(
            '<div class="stack s16"><div class="card-title">Mitigation 전/후</div>'
            '<div class="mit-legend"><span><i style="border:2px solid #5b6576"></i>보정 전</span>'
            '<span><i style="background:var(--color-chart-primary)"></i>보정 후</span></div><div>'
            + row("DI Ratio", b["di_ratio"], a["di_ratio"], c["di_max"])
            + row("TPR 차이", b["tpr_diff"], a["tpr_diff"], eo_scale)
            + row("FPR 차이", b["fpr_diff"], a["fpr_diff"], eo_scale)
            + row("AUC", b["auc"] - auc_lo, a["auc"] - auc_lo, max(b["auc"], a["auc"]) - auc_lo + 0.005,
                  f'{b["auc"]:.3f} → {a["auc"]:.3f} ({drop})')
            + "</div></div>"
        )

# ---- 모델 공정성 요약 (두 보호 속성) -----------------------------------------
with st.container(border=True, key="card_fair_summary"):
    def col(title: str, f: dict) -> str:
        pill = '<span class="pill green">● 충족</span>' if f["is_fair"] else '<span class="pill red">● 기준 이탈</span>'
        rows = "".join(
            f'<div class="frow"><span class="n">{GROUP_KR.get(n, n)}</span>'
            f'<span class="track"><span style="width:{r * 100:.0f}%"></span></span>'
            f'<span class="p">{r * 100:.0f}%</span></div>'
            for n, r in f["group_approval_rates"].items()
        )
        return (f'<div><div class="fair-h"><span class="t">{title}</span><span class="di">DI {f["di_ratio"]:.2f}</span>{pill}</div>'
                f'{rows}</div>')

    html(
        '<div class="stack s16"><div class="card-head"><div class="card-title">모델 공정성 요약</div><div class="card-sub">성별 · 연령대</div></div>'
        f'<div class="fair-grid">{"".join(col(name, f) for name, f in summary.items())}</div>'
        f'<div class="fair-note">집단별 승인율 · 기준 DI {c["di_min"]}~{c["di_max"]}</div></div>'
    )
