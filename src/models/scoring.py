"""신용 점수·리스크 등급 규칙. API(/predict)와 심사 통계(src/models/export_dashboard.py)가 같은 규칙을 쓴다.

신용 점수 = 내림((1 - 부도 확률) × 1000)
  내림이라 부도 확률이 0.5보다 크면 항상 499점 이하(E등급)가 되어, E등급 = 거절이 된다.
  반올림을 쓰면 부도 확률 0.5000~0.5005인 고객이 500점(D등급)인데 거절되어 등급과 판정이 어긋났다
  (Test 22,500명 중 12명). 부도 확률이 정확히 0.5일 때만 500점(D등급)이면서 거절된다.
"""

import math

import numpy as np

from src.config import CREDIT_SCORE_MAX, RISK_GRADES


def credit_score(probability: float) -> int:
    """부도 확률(0~1) -> 신용 점수(0~1000)."""
    return int(math.floor((1 - probability) * CREDIT_SCORE_MAX))


def credit_scores(probabilities: np.ndarray) -> np.ndarray:
    """credit_score()를 여러 고객에게 한 번에 (float64로 계산해 API 한 건 계산과 같은 값이 나온다)."""
    return np.floor((1 - np.asarray(probabilities, dtype=np.float64)) * CREDIT_SCORE_MAX).astype(int)


def risk_grade(score: int) -> tuple[str, str]:
    """신용 점수 -> (등급, 위험 수준). 구간은 config.RISK_GRADES."""
    for grade, lower, level in RISK_GRADES:
        if score >= lower:
            return grade, level
    return RISK_GRADES[-1][0], RISK_GRADES[-1][2]
