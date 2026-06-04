"""
functions.py
------------
테스트 함수 및 정확한 적분 참값을 정의한다.

각 함수는 다음을 포함하는 딕셔너리로 구성된다.
- func      : 1차원 함수, 입력 x는 np.ndarray
- func_nd   : 다차원 함수, 입력 X는 shape (N, d)
- exact     : 1차원 정확한 적분값
- exact_nd  : 다차원 정확한 적분값
- bounds    : 기본 적분 구간
- label     : 그래프 표시용 이름
- kind      : 함수의 성격
"""

import numpy as np
from scipy.special import erf


# ──────────────────────────────────────────────────────────────────────────────
# 1차원 테스트 함수
# ──────────────────────────────────────────────────────────────────────────────

def _sin(x):
    """
    f(x) = sin(x)
    구간 [0, pi], 참값 = 2

    가장 기본적인 매끄러운 함수이다.
    """
    return np.sin(x)


def _sin_exact(a, b):
    return -np.cos(b) + np.cos(a)


def _sin10x(x):
    """
    f(x) = sin(10x)
    구간 [0, pi/2], 참값 = 0.2

    짧은 구간 안에 진동이 여러 번 들어가는 함수이다.
    일반적인 sin(x)보다 격자 간격에 훨씬 민감하므로,
    n이 작을 때 수치적분 오차가 커질 수 있다.
    """
    return np.sin(10.0 * x)


def _sin10x_exact(a, b):
    # ∫ sin(10x) dx = -cos(10x) / 10
    return (-np.cos(10.0 * b) + np.cos(10.0 * a)) / 10.0


def _gaussian_peak(x):
    """
    f(x) = exp(-100(x-0.5)^2)
    구간 [0, 1]

    가운데에 좁은 봉우리가 있는 함수이다.
    """
    return np.exp(-100.0 * (x - 0.5) ** 2)


def _gaussian_peak_exact(a, b):
    # ∫ exp(-100(x-0.5)^2) dx
    # = sqrt(pi)/(2*10) * [erf(10(x-0.5))]
    c = 10.0
    return (np.sqrt(np.pi) / (2.0 * c)) * (
        erf(c * (b - 0.5)) - erf(c * (a - 0.5))
    )


def _runge(x):
    """
    f(x) = 1 / (1 + 25x^2)
    구간 [-1, 1]

    가운데가 크고 양쪽으로 갈수록 빠르게 감소하는 함수이다.
    """
    return 1.0 / (1.0 + 25.0 * x ** 2)


def _runge_exact(a, b):
    # ∫ 1/(1+25x^2) dx = (1/5) arctan(5x)
    return (np.arctan(5.0 * b) - np.arctan(5.0 * a)) / 5.0


def _step(x):
    """
    f(x) = 0, x < 0.5
         = 1, x >= 0.5
    구간 [0, 1], 참값 = 0.5

    불연속점이 있는 함수이다.
    """
    return np.where(x < 0.5, 0.0, 1.0)


def _step_exact(a, b):
    # ∫_a^b step(x) dx = [0.5, b]와 [a, b]가 겹치는 길이
    return max(0.0, min(b, 1.0) - max(a, 0.5))


def _steep_sigmoid(x):
    """
    f(x) = 1 / (1 + exp(-80(x-0.37)))
    구간 [0, 1]

    x=0.37 근처에서 급격히 변하는 연속 함수이다.
    중심이 0.5가 아니므로 대칭성 때문에 오차가 인위적으로 사라지는 문제가 없다.
    """
    k = 80.0
    c = 0.37
    z = np.clip(-k * (x - c), -700.0, 700.0)
    return 1.0 / (1.0 + np.exp(z))


def _steep_sigmoid_exact(a, b):
    k = 80.0
    c = 0.37
    return (
        np.logaddexp(0.0, k * (b - c))
        - np.logaddexp(0.0, k * (a - c))
    ) / k


# ──────────────────────────────────────────────────────────────────────────────
# 고차원 테스트 함수
# ──────────────────────────────────────────────────────────────────────────────

def _exp_product_nd(X):
    """
    f(x1, ..., xd) = exp(x1 + ... + xd)
    구간 [0, 1]^d, 참값 = (e - 1)^d
    """
    return np.exp(X.sum(axis=1))


def _exp_product_exact_nd(a, b, dim):
    # 일반 구간 [a, b]^d 기준
    return (np.exp(b) - np.exp(a)) ** dim


def _sum_of_squares_nd(X):
    """
    f(x1, ..., xd) = x1^2 + ... + xd^2
    구간 [0, 1]^d, 참값 = d / 3
    """
    return (X ** 2).sum(axis=1)


def _sum_of_squares_exact_nd(a, b, dim):
    # ∫_[a,b]^d (x1^2 + ... + xd^2) dx
    # = d * (∫_a^b x^2 dx) * (b-a)^(d-1)
    return dim * ((b ** 3 - a ** 3) / 3.0) * ((b - a) ** (dim - 1))


# ──────────────────────────────────────────────────────────────────────────────
# 함수 레지스트리
# ──────────────────────────────────────────────────────────────────────────────

FUNCTIONS = {
    # 1차원 함수
    "sin": {
        "func": _sin,
        "func_nd": None,
        "exact": _sin_exact,
        "exact_nd": None,
        "bounds": (0.0, np.pi),
        "label": r"$\sin(x)$",
        "kind": "smooth",
    },
    "sin10x": {
        "func": _sin10x,
        "func_nd": None,
        "exact": _sin10x_exact,
        "exact_nd": None,
        "bounds": (0.0, np.pi / 2.0),
        "label": r"$\sin(10x)$",
        "kind": "oscillatory",
    },
    "gaussian_peak": {
        "func": _gaussian_peak,
        "func_nd": None,
        "exact": _gaussian_peak_exact,
        "exact_nd": None,
        "bounds": (0.0, 1.0),
        "label": r"$e^{-100(x-0.5)^2}$",
        "kind": "peaked",
    },
    "runge": {
        "func": _runge,
        "func_nd": None,
        "exact": _runge_exact,
        "exact_nd": None,
        "bounds": (-1.0, 1.0),
        "label": r"$\frac{1}{1+25x^2}$",
        "kind": "peaked",
    },
    "step": {
        "func": _step,
        "func_nd": None,
        "exact": _step_exact,
        "exact_nd": None,
        "bounds": (0.0, 1.0),
        "label": "Step Function",
        "kind": "discontinuous",
    },
    "steep_sigmoid": {
        "func": _steep_sigmoid,
        "func_nd": None,
        "exact": _steep_sigmoid_exact,
        "exact_nd": None,
        "bounds": (0.0, 1.0),
        "label": r"$\frac{1}{1+e^{-80(x-0.5)}}$",
        "kind": "steep",
    },

    # 고차원 함수
    "exp_product": {
        "func": None,
        "func_nd": _exp_product_nd,
        "exact": None,
        "exact_nd": _exp_product_exact_nd,
        "bounds": (0.0, 1.0),
        "label": r"$\prod e^{x_i}$",
        "kind": "highdim",
    },
    "sum_of_squares": {
        "func": None,
        "func_nd": _sum_of_squares_nd,
        "exact": None,
        "exact_nd": _sum_of_squares_exact_nd,
        "bounds": (0.0, 1.0),
        "label": r"$\sum x_i^2$",
        "kind": "highdim",
    },
}


def get_function(name: str) -> dict:
    """이름으로 함수 정보 딕셔너리를 반환한다."""
    if name not in FUNCTIONS:
        raise KeyError(
            f"알 수 없는 함수 이름: {name}. "
            f"사용 가능: {list(FUNCTIONS.keys())}"
        )
    return FUNCTIONS[name]


def list_functions() -> list:
    """사용 가능한 함수 이름 목록을 반환한다."""
    return list(FUNCTIONS.keys())
