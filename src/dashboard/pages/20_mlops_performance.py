"""MLops 01 모델 성능 (과제 탭 '모델 성능'): GET /metrics → 지표 카드, ROC·PR 곡선(SVG), 혼동행렬 히트맵"""

import streamlit as st

from api_client import get, show_error
from common import html, header, mlops_sidebar, setup, stat_cards, svg_img

setup("모델 성능")
mlops_sidebar(0)
header("모델 성능")

FONT = "IBM Plex Sans KR, Malgun Gothic, Apple SD Gothic Neo, sans-serif"   # 피그마 글꼴
NAVY, GRID, MUTED = "#1f3a5f", "#e3e7ee", "#5b6576"   # 피그마 토큰

# ---------------------------------------------------------------------------
# 데이터: GET /metrics (기준 충족 여부 meets_target도 API가 판정)
# ---------------------------------------------------------------------------
m = get("/metrics")
if m is None:
    show_error("retry_metrics")
    st.stop()

t, ok = m["targets"], m["meets_target"]


def chip(passed: bool):
    return ("● 목표 충족", "green") if passed else ("● 목표 미달", "red")


METRICS = [  # (라벨, 값, 칩, 톤, 보조 문구)
    ("Test AUC-ROC", f"{m['auc']:.3f}", *chip(ok["auc"]), f"목표 {t['auc']} 이상"),
    ("Test KS Statistic", f"{m['ks']:.3f}", *chip(ok["ks"]), f"목표 {t['ks']} 이상"),
    ("PSI", f"{m['psi']:.4f}", *chip(ok["psi"]), f"목표 {t['psi']} 미만"),
    ("씬파일러 AUC 향상", f"{m['thin_filer_auc_uplift']:+.3f}", *chip(ok["thin_filer_auc_uplift"]),
     f"목표 +{t['thin_filer_auc_uplift']} 이상<br>비교 대상: 전통 변수만 쓴 모델"),
]
CM = m["confusion_matrix"]
CONFUSION = {"TN": CM["tn"], "FP": CM["fp"], "FN": CM["fn"], "TP": CM["tp"]}
AUC = m["auc"]
ROC = m["roc_curve"]
PR = m["pr_curve"]
N = sum(CONFUSION.values())
BASE_RATE = (CM["tp"] + CM["fn"]) / N if N else 0
OP_RECALL, OP_PRECISION = m["recall"], m["precision"]   # 운영점 (threshold 기준)

# 그래프 영역 (SVG 좌표): 왼쪽·아래에 눈금 글자 자리
W, H, L, T, R, B = 320, 268, 34, 8, 312, 240


def X(v: float) -> float:
    return L + v * (R - L)


def Y(v: float) -> float:
    return B - v * (B - T)


def _axes() -> str:
    """흰 바탕 + 0.25 간격 격자 + 0 / 0.5 / 1.0 눈금 (피그마)."""
    grid = "".join(
        f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{B}" stroke="{GRID}"/>'
        f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="{GRID}"/>'
        for v in (0.25, 0.5, 0.75, 1.0)
    )
    ticks = "".join(
        f'<text x="{X(v):.1f}" y="{B + 16}" font-size="11" fill="{MUTED}" text-anchor="middle">{lbl}</text>'
        f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{lbl}</text>'
        for v, lbl in ((0, "0"), (0.5, "0.5"), (1, "1.0"))
    )
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="{FONT}">'
            f'<rect x="{L}" y="{T}" width="{R - L}" height="{B - T}" fill="#fff"/>{grid}'
            f'<line x1="{L}" y1="{B}" x2="{R}" y2="{B}" stroke="#9aa1b2"/><line x1="{L}" y1="{T}" x2="{L}" y2="{B}" stroke="#9aa1b2"/>{ticks}')


def _curve(xs, ys) -> tuple[str, str]:
    pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, ys))
    area = f"{X(xs[0]):.1f},{B} {pts} {X(xs[-1]):.1f},{B}"
    return pts, area


def roc_svg() -> str:
    pts, area = _curve(ROC["fpr"], ROC["tpr"])
    return (
        _axes()
        + f'<polygon points="{area}" fill="{GRID}" fill-opacity="0.7"/>'
        + f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(1)}" y2="{Y(1)}" stroke="#5b6576" stroke-dasharray="4 3"/>'
        + f'<text x="{X(0.55):.1f}" y="{Y(0.47):.1f}" font-size="11" fill="{MUTED}">무작위 추측 (0.5)</text>'
        + f'<polyline points="{pts}" fill="none" stroke="{NAVY}" stroke-width="2"/>'
        + f'<text x="{X(0.97):.1f}" y="{Y(0.14):.1f}" font-size="15" font-weight="700" fill="#13233a" text-anchor="end">AUC {AUC:.3f}</text>'
        + f'<text x="{X(0.97):.1f}" y="{Y(0.07):.1f}" font-size="11" fill="{MUTED}" text-anchor="end">목표 {t["auc"]} 이상</text></svg>'
    )


def pr_svg() -> str:
    pts, area = _curve(PR["recall"], PR["precision"])
    by = Y(BASE_RATE)
    return (
        _axes()
        + f'<polygon points="{area}" fill="{GRID}" fill-opacity="0.7"/>'
        + f'<line x1="{L}" y1="{by:.1f}" x2="{R}" y2="{by:.1f}" stroke="#5b6576" stroke-dasharray="4 3"/>'
        + f'<text x="{X(0.02):.1f}" y="{by - 5:.1f}" font-size="11" fill="{MUTED}">기준선 {BASE_RATE:.3f} (부도율)</text>'
        + f'<polyline points="{pts}" fill="none" stroke="{NAVY}" stroke-width="2"/>'
        + f'<circle cx="{X(OP_RECALL):.1f}" cy="{Y(OP_PRECISION):.1f}" r="5" fill="#fff" stroke="{NAVY}" stroke-width="2"/>'
        + f'<text x="{X(OP_RECALL) - 6:.1f}" y="{Y(OP_PRECISION) + 18:.1f}" font-size="11" fill="#3a4557" text-anchor="end">'
        f'운영점 (기준 {m["threshold"]})</text></svg>'
    )


# ---------------------------------------------------------------------------
# 화면
# ---------------------------------------------------------------------------
CURVE_EMPTY = "곡선 데이터가 아직 없습니다. 데이터가 있는 PC에서 `python -X utf8 -m src.models.export_metrics`를 실행해 models/metrics_results_v1.0.json을 갱신하세요."
OP = f"Recall {OP_RECALL:.2f} · Precision {OP_PRECISION:.2f}"   # 운영점 (기준 부도 확률)
stat_cards(METRICS, cols=4)

c1, c2, c3 = st.columns(3)
with c1:
    with st.container(border=True, key="card_roc"):
        html(f'<div class="card-head"><div class="card-title">ROC Curve</div><div class="card-sub mono" style="font-size:11px">{OP}</div></div>')
        if ROC.get("fpr"):
            html(svg_img(roc_svg()))
        else:
            st.info(CURVE_EMPTY)
        html('<div class="chart-cap">가로 FPR (정상 고객을 부도로 본 비율) · 세로 TPR (부도 고객을 맞힌 비율)</div>')
with c2:
    with st.container(border=True, key="card_pr"):
        html(f'<div class="card-head"><div class="card-title">PR Curve</div><div class="card-sub mono" style="font-size:11px">{OP}</div></div>')
        if PR.get("recall"):
            html(svg_img(pr_svg()))
        else:
            st.info(CURVE_EMPTY)
        html('<div class="chart-cap">가로 Recall (부도 고객을 찾아낸 비율) · 세로 Precision (부도 예측이 맞은 비율)</div>')
with c3:
    with st.container(border=True, key="card_cm"):
        html(f'<div class="card-head"><div class="card-title">혼동행렬</div><div class="card-sub mono">n = {N:,}</div></div>')
        cm = CONFUSION

        def heat(v: int) -> str:   # 히트맵: 건수가 많을수록 진하게. 피그마 팔레트 #e8f0fb(연함) ~ #9cb3cf(진함)
            share = v / max(CONFUSION.values())
            lo, hi = (232, 240, 251), (156, 179, 207)
            return "rgb({}, {}, {})".format(*(round(a + (b - a) * share) for a, b in zip(lo, hi)))
        html(
            f"""
            <div class="cm">
                <div class="rl">실제 정상</div>
                <div class="c" style="background:{heat(cm['TN'])}"><div class="t">TN</div><div class="n">{cm['TN']:,}</div></div>
                <div class="c" style="background:{heat(cm['FP'])}"><div class="t">FP</div><div class="n">{cm['FP']:,}</div></div>
                <div class="rl">실제 부도</div>
                <div class="c" style="background:{heat(cm['FN'])}"><div class="t">FN</div><div class="n">{cm['FN']:,}</div></div>
                <div class="c" style="background:{heat(cm['TP'])}"><div class="t">TP</div><div class="n">{cm['TP']:,}</div></div>
            </div>
            <div class="chart-cap" style="margin-top:12px">열: 예측 정상 · 예측 부도</div>
            """
        )
