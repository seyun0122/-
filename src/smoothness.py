"""
smoothness.py
-------------
함수의 완만도(smoothness)를 수치적으로 분석한다.

완만도 지표:
  1. 2차 도함수의 최대 절댓값  →  격자 기반 방법(Trapezoidal, Midpoint)의
     이론적 오차 상한과 직결된다. (오차 ∝ max|f''| · h²)
  2. 함수값의 표준편차  →  Monte Carlo 분산과 직결된다. (분산 ∝ Var[f] / N)
  3. 전체 변동(Total Variation)  →  함수가 구간에서 얼마나 오르내리는지
"""

import numpy as np
from typing import Callable


def second_derivative_max(func: Callable, a: float, b: float,
                           n: int = 10_000) -> float:
    """
    수치 2차 도함수의 최대 절댓값을 반환한다.
    중앙 차분법: f''(x) ≈ [f(x+h) - 2f(x) + f(x-h)] / h²
    """
    x = np.linspace(a, b, n)
    h = x[1] - x[0]
    f = func(x)
    # 내부 점들에 대해서만 계산 (경계 제외)
    f2 = (f[:-2] - 2 * f[1:-1] + f[2:]) / h ** 2
    return float(np.max(np.abs(f2)))


def function_variance(func: Callable, a: float, b: float,
                      n: int = 10_000) -> float:
    """
    구간 [a,b]에서 균등 표본의 분산을 반환한다.
    Monte Carlo 오차의 표준편차 ∝ std[f(X)] / √N 이므로
    이 값이 클수록 MC 방법의 수렴이 느리다.
    """
    x = np.linspace(a, b, n)
    f = func(x)
    return float(np.var(f))


def total_variation(func: Callable, a: float, b: float,
                    n: int = 10_000) -> float:
    """
    전체 변동(Total Variation) = Σ |f(xᵢ₊₁) - f(xᵢ)|
    값이 클수록 함수가 급격하게 변화한다.
    """
    x = np.linspace(a, b, n)
    f = func(x)
    return float(np.sum(np.abs(np.diff(f))))


def analyze(func: Callable, a: float, b: float,
            name: str = "") -> dict:
    """
    세 가지 완만도 지표를 모두 계산해 딕셔너리로 반환한다.

    Returns
    -------
    dict with keys:
      name, max_second_deriv, variance, total_variation, summary
    """
    d2 = second_derivative_max(func, a, b)
    var = function_variance(func, a, b)
    tv  = total_variation(func, a, b)

    # 완만도 종합 판정 (단순 기준)
    if d2 < 10 and tv < 5:
        summary = "smooth (완만)"
    elif d2 < 100 and tv < 20:
        summary = "moderate (보통)"
    else:
        summary = "rough (급격)"

    return {
        "name"             : name,
        "max_second_deriv" : d2,
        "variance"         : var,
        "total_variation"  : tv,
        "summary"          : summary,
    }


def print_report(func: Callable, a: float, b: float, name: str = "") -> None:
    """분석 결과를 콘솔에 출력한다."""
    r = analyze(func, a, b, name)
    print(f"\n{'='*50}")
    print(f"  함수 완만도 분석: {r['name']}")
    print(f"{'='*50}")
    print(f"  max|f''(x)|       = {r['max_second_deriv']:.4e}")
    print(f"  Var[f(X)]         = {r['variance']:.4e}")
    print(f"  Total Variation   = {r['total_variation']:.4e}")
    print(f"  종합 판정          : {r['summary']}")
    print(f"{'='*50}\n")
