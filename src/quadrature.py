"""
quadrature.py
-------------
격자 기반 수치적분 방법 구현.

  - midpoint()      : Midpoint Rule  (Riemann Sum)
  - trapezoidal()   : Trapezoidal Rule
  - simpson()       : Simpson's Rule  (n은 반드시 짝수)
  - gauss()         : Gauss-Legendre 구적법

모든 1차원 함수는 (a, b, n) → float 인터페이스를 따른다.
고차원 함수는 _nd 접미사를 갖고 (func_nd, a, b, dim, n) → float 인터페이스를 따른다.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss
from typing import Callable


# ──────────────────────────────────────────────────────────────────────────────
# 1차원 격자 기반 방법
# ──────────────────────────────────────────────────────────────────────────────

def midpoint(func: Callable, a: float, b: float, n: int) -> float:
    """
    Midpoint Rule (중점 합산 공식)
    구간 [a,b]를 n 등분하여 각 소구간의 중점에서 함수값을 평가한다.

    오차 이론: |E| ≤ (b-a)³ / (24n²) · max|f''(x)|
    """
    h = (b - a) / n
    x = a + h * (np.arange(n) + 0.5)   # 각 소구간의 중점
    return h * np.sum(func(x))


def trapezoidal(func: Callable, a: float, b: float, n: int) -> float:
    """
    Trapezoidal Rule (사다리꼴 공식)
    구간 [a,b]를 n 등분하여 인접한 두 점을 사다리꼴로 근사한다.

    오차 이론: |E| ≤ (b-a)³ / (12n²) · max|f''(x)|
    """
    x = np.linspace(a, b, n + 1)
    f = func(x)
    return (b - a) / (2 * n) * (f[0] + 2 * np.sum(f[1:-1]) + f[-1])


def simpson(func: Callable, a: float, b: float, n: int) -> float:
    """
    Simpson's Rule (심프슨 공식)
    n은 짝수여야 한다. 홀수가 입력되면 n+1 로 올림 처리한다.

    오차 이론: |E| ≤ (b-a)⁵ / (180n⁴) · max|f⁽⁴⁾(x)|
    """
    if n % 2 != 0:
        n += 1
    x = np.linspace(a, b, n + 1)
    f = func(x)
    # 계수: 1, 4, 2, 4, 2, ..., 4, 1
    coeffs = np.ones(n + 1)
    coeffs[1:-1:2] = 4   # 홀수 인덱스
    coeffs[2:-2:2] = 2   # 짝수 인덱스 (경계 제외)
    return (b - a) / (3 * n) * np.dot(coeffs, f)


def gauss(func: Callable, a: float, b: float, n: int) -> float:
    """
    Gauss-Legendre 구적법
    n점 Gauss-Legendre 구적 → 차수 2n-1 이하 다항식에 대해 정확하다.

    표본점과 가중치는 [-1,1] 위에서 구하고
    구간 변환 x = ((b-a)t + (b+a)) / 2 를 사용한다.

    오차 이론: 해석 함수에 대해 지수적으로 수렴
    """
    # numpy의 leggauss: n점 Gauss-Legendre 노드와 가중치 반환
    nodes, weights = leggauss(n)
    # [-1,1] → [a,b] 구간 변환
    x = 0.5 * (b - a) * nodes + 0.5 * (b + a)
    return 0.5 * (b - a) * np.dot(weights, func(x))


# ──────────────────────────────────────────────────────────────────────────────
# 고차원 격자 기반 방법 (텐서곱 확장)
# ──────────────────────────────────────────────────────────────────────────────

def midpoint_nd(func_nd: Callable, a: float, b: float,
                dim: int, n: int) -> float:
    """
    d차원 Midpoint Rule (텐서곱)
    각 축을 n 등분 → 총 n^d 개의 격자점.

    차원이 커질수록 n^d 의 계산량으로 급격히 증가한다 (차원의 저주).
    """
    h = (b - a) / n
    # 각 축의 중점 좌표
    mid_1d = a + h * (np.arange(n) + 0.5)
    # meshgrid로 d차원 격자 생성
    grids = np.meshgrid(*([mid_1d] * dim), indexing='ij')
    # shape: (n^d, d)
    points = np.stack([g.ravel() for g in grids], axis=1)
    f_vals = func_nd(points)
    return (h ** dim) * np.sum(f_vals)


def trapezoidal_nd(func_nd: Callable, a: float, b: float,
                   dim: int, n: int) -> float:
    """
    d차원 Trapezoidal Rule (텐서곱)
    각 축을 n 등분 → 총 (n+1)^d 개의 격자점.
    """
    x_1d = np.linspace(a, b, n + 1)
    h = (b - a) / n

    grids = np.meshgrid(*([x_1d] * dim), indexing='ij')
    points = np.stack([g.ravel() for g in grids], axis=1)

    # 각 축의 가중치: 경계=1, 내부=2 → 1차원 Trapezoidal 계수
    w_1d = np.ones(n + 1)
    w_1d[1:-1] = 2.0
    # d차원 가중치 = 각 축 가중치의 텐서곱
    w_grids = np.meshgrid(*([w_1d] * dim), indexing='ij')
    weights = np.ones_like(w_grids[0])
    for wg in w_grids:
        weights = weights * wg

    f_vals = func_nd(points)
    factor = (h / 2) ** dim
    return factor * np.dot(weights.ravel(), f_vals)


def simpson_nd(func_nd: Callable, a: float, b: float,
               dim: int, n: int) -> float:
    """
    d차원 Simpson's Rule (텐서곱)
    n은 짝수여야 한다.
    """
    if n % 2 != 0:
        n += 1
    x_1d = np.linspace(a, b, n + 1)
    h = (b - a) / n

    grids = np.meshgrid(*([x_1d] * dim), indexing='ij')
    points = np.stack([g.ravel() for g in grids], axis=1)

    # 1차원 Simpson 계수
    c = np.ones(n + 1)
    c[1:-1:2] = 4
    c[2:-2:2] = 2

    # d차원 가중치 = 텐서곱
    c_grids = np.meshgrid(*([c] * dim), indexing='ij')
    weights = np.ones_like(c_grids[0])
    for cg in c_grids:
        weights = weights * cg

    f_vals = func_nd(points)
    factor = (h / 3) ** dim
    return factor * np.dot(weights.ravel(), f_vals)


def gauss_nd(func_nd: Callable, a: float, b: float,
             dim: int, n: int) -> float:
    """
    d차원 Gauss-Legendre 구적법 (텐서곱)
    """
    nodes_1d, weights_1d = leggauss(n)
    # [-1,1] → [a,b]
    x_1d = 0.5 * (b - a) * nodes_1d + 0.5 * (b + a)
    w_1d = 0.5 * (b - a) * weights_1d

    grids = np.meshgrid(*([x_1d] * dim), indexing='ij')
    w_grids = np.meshgrid(*([w_1d] * dim), indexing='ij')

    points = np.stack([g.ravel() for g in grids], axis=1)
    weights = np.ones_like(w_grids[0])
    for wg in w_grids:
        weights = weights * wg

    f_vals = func_nd(points)
    return np.dot(weights.ravel(), f_vals)


# ──────────────────────────────────────────────────────────────────────────────
# 통합 인터페이스
# ──────────────────────────────────────────────────────────────────────────────

_1D_METHODS = {
    "midpoint"    : midpoint,
    "trapezoidal" : trapezoidal,
    "simpson"     : simpson,
    "gauss"       : gauss,
}

_ND_METHODS = {
    "midpoint"    : midpoint_nd,
    "trapezoidal" : trapezoidal_nd,
    "simpson"     : simpson_nd,
    "gauss"       : gauss_nd,
}


def integrate_1d(method: str, func: Callable,
                 a: float, b: float, n: int) -> float:
    """1차원 적분. method: 'midpoint'|'trapezoidal'|'simpson'|'gauss'"""
    if method not in _1D_METHODS:
        raise ValueError(f"알 수 없는 방법: {method}")
    return _1D_METHODS[method](func, a, b, n)


def integrate_nd(method: str, func_nd: Callable,
                 a: float, b: float, dim: int, n: int) -> float:
    """다차원 적분. method: 'midpoint'|'trapezoidal'|'simpson'|'gauss'"""
    if method not in _ND_METHODS:
        raise ValueError(f"알 수 없는 방법: {method}")
    return _ND_METHODS[method](func_nd, a, b, dim, n)
