"""
functions.py
------------
테스트 함수 및 정확한 적분 참값을 정의한다.

각 함수는 다음을 포함하는 딕셔너리로 구성된다:
  - func     : (x: np.ndarray) -> np.ndarray  (1차원용)
  - func_nd  : (X: np.ndarray[N, d]) -> np.ndarray[N]  (다차원용, 없으면 None)
  - exact    : (a, b) -> float  (1차원 참값 계산 함수)
  - exact_nd : (a, b, dim) -> float  (다차원 참값 계산 함수, 없으면 None)
  - bounds   : (a, b)  기본 적분 구간
  - label    : 그래프 표시용 이름
  - kind     : "smooth" | "peaked" | "discontinuous" | "highdim"
"""

import numpy as np
from scipy.special import erf

# ──────────────────────────────────────────────────────────────────────────────
# 1차원 테스트 함수
# ──────────────────────────────────────────────────────────────────────────────

def _sin(x):
    """f(x) = sin(x),  구간 [0, π],  참값 = 2"""
    return np.sin(x)

def _sin_exact(a, b):
    return -np.cos(b) + np.cos(a)   # ∫sin(x)dx = -cos(x)


def _gaussian_peak(x):
    """f(x) = exp(-100(x-0.5)²),  구간 [0,1],  뾰족한 봉우리"""
    return np.exp(-100 * (x - 0.5) ** 2)

def _gaussian_peak_exact(a, b):
    # ∫exp(-100(x-0.5)²)dx = (√π/10) * [erf(10(x-0.5))] from a to b
    c = 10.0
    return (np.sqrt(np.pi) / (2 * c)) * (erf(c * (b - 0.5)) - erf(c * (a - 0.5)))


def _runge(x):
    """f(x) = 1/(1+25x²),  구간 [-1,1],  Runge 함수 — 양 끝에서 급격히 변화"""
    return 1.0 / (1.0 + 25.0 * x ** 2)

def _runge_exact(a, b):
    # ∫1/(1+25x²)dx = (1/5)*arctan(5x)
    return (1.0 / 5.0) * (np.arctan(5 * b) - np.arctan(5 * a))


def _step(x):
    """
    f(x) = 0  (x < 0.5)
           1  (x >= 0.5)
    구간 [0,1],  참값 = 0.5
    불연속점이 x=0.5에 존재 → 격자 기반 방법이 고전하는 대표 케이스
    """
    return np.where(x < 0.5, 0.0, 1.0)

def _step_exact(a, b):
    # ∫_a^b step(x)dx = max(0, min(b,1) - max(a,0.5))
    return max(0.0, min(b, 1.0) - max(a, 0.5))


# ──────────────────────────────────────────────────────────────────────────────
# 고차원 테스트 함수
# ──────────────────────────────────────────────────────────────────────────────

def _exp_product_nd(X):
    """
    f(x₁,...,xd) = exp(x₁ + x₂ + ... + xd) = ∏ exp(xᵢ)
    구간 [0,1]^d,  참값 = (e-1)^d
    X : shape (N, d)
    """
    return np.exp(X.sum(axis=1))

def _exp_product_exact_nd(a, b, dim):
    # ∫₀¹ exp(xᵢ) dxᵢ = e - 1  →  참값 = (e-1)^d
    return (np.e - 1) ** dim


def _sum_of_squares_nd(X):
    """
    f(x₁,...,xd) = x₁² + x₂² + ... + xd²
    구간 [0,1]^d,  참값 = d/3
    X : shape (N, d)
    """
    return (X ** 2).sum(axis=1)

def _sum_of_squares_exact_nd(a, b, dim):
    # ∫₀¹ xᵢ² dxᵢ = 1/3  →  참값 = d/3
    return dim / 3.0


# ──────────────────────────────────────────────────────────────────────────────
# 함수 레지스트리
# ──────────────────────────────────────────────────────────────────────────────

FUNCTIONS = {
    # ── 1차원 ──────────────────────────────────────────────────────────────────
    "sin": {
        "func"      : _sin,
        "func_nd"   : None,
        "exact"     : _sin_exact,
        "exact_nd"  : None,
        "bounds"    : (0, np.pi),
        "label"     : r"$\sin(x)$",
        "kind"      : "smooth",
    },
    "gaussian_peak": {
        "func"      : _gaussian_peak,
        "func_nd"   : None,
        "exact"     : _gaussian_peak_exact,
        "exact_nd"  : None,
        "bounds"    : (0, 1),
        "label"     : r"$e^{-100(x-0.5)^2}$",
        "kind"      : "peaked",
    },
    "runge": {
        "func"      : _runge,
        "func_nd"   : None,
        "exact"     : _runge_exact,
        "exact_nd"  : None,
        "bounds"    : (-1, 1),
        "label"     : r"$\frac{1}{1+25x^2}$  (Runge)",
        "kind"      : "peaked",
    },
    "step": {
        "func"      : _step,
        "func_nd"   : None,
        "exact"     : _step_exact,
        "exact_nd"  : None,
        "bounds"    : (0, 1),
        "label"     : r"Step Function",
        "kind"      : "discontinuous",
    },
    # ── 고차원 ────────────────────────────────────────────────────────────────
    "exp_product": {
        "func"      : None,
        "func_nd"   : _exp_product_nd,
        "exact"     : None,
        "exact_nd"  : _exp_product_exact_nd,
        "bounds"    : (0, 1),
        "label"     : r"$\prod e^{x_i}$",
        "kind"      : "highdim",
    },
    "sum_of_squares": {
        "func"      : None,
        "func_nd"   : _sum_of_squares_nd,
        "exact"     : None,
        "exact_nd"  : _sum_of_squares_exact_nd,
        "bounds"    : (0, 1),
        "label"     : r"$\sum x_i^2$",
        "kind"      : "highdim",
    },
}


def get_function(name: str) -> dict:
    """이름으로 함수 정보 딕셔너리를 반환한다."""
    if name not in FUNCTIONS:
        raise KeyError(f"알 수 없는 함수 이름: '{name}'. "
                       f"사용 가능: {list(FUNCTIONS.keys())}")
    return FUNCTIONS[name]


def list_functions() -> list:
    return list(FUNCTIONS.keys())