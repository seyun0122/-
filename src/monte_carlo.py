"""
monte_carlo.py
--------------
Monte Carlo 계열 적분 근사법 구현.

  - monte_carlo()    : 표준 Monte Carlo (단순 무작위 표본)
  - quasi_mc()       : Quasi-Monte Carlo  (Halton 수열 기반 저불일치 표본)
  - mcmc_integrate() : MCMC (Metropolis-Hastings 알고리즘 기반)

모든 메서드는 단일 추정값과 함께 표준 오차 추정도 지원한다.
"""

import numpy as np
from typing import Callable, Tuple, Optional


# ──────────────────────────────────────────────────────────────────────────────
# 표준 Monte Carlo
# ──────────────────────────────────────────────────────────────────────────────

def monte_carlo(func: Callable, a: float, b: float,
                n: int, seed: Optional[int] = None) -> float:
    """
    표준 Monte Carlo 적분 (1차원)

    ∫_a^b f(x)dx ≈ (b-a) · (1/N) Σ f(Xᵢ),   Xᵢ ~ Uniform(a, b)

    수렴 속도: O(N^{-1/2})  — 함수의 형태와 무관
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(a, b, n)
    return (b - a) * np.mean(func(x))


def monte_carlo_nd(func_nd: Callable, a: float, b: float,
                   dim: int, n: int,
                   seed: Optional[int] = None) -> float:
    """
    표준 Monte Carlo 적분 (다차원)

    ∫_{[a,b]^d} f(x)dx ≈ (b-a)^d · (1/N) Σ f(Xᵢ),   Xᵢ ~ Uniform([a,b]^d)
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(a, b, (n, dim))
    return (b - a) ** dim * np.mean(func_nd(X))


def monte_carlo_stats(func: Callable, a: float, b: float,
                      n: int, repeat: int = 30,
                      seed: Optional[int] = None
                      ) -> Tuple[float, float]:
    """
    Monte Carlo 를 repeat 회 반복하여 평균 추정값과 표준편차를 반환한다.
    (오차의 안정성 분석용)

    Returns
    -------
    mean_estimate : float  — 반복 추정값의 평균
    std_estimate  : float  — 반복 추정값의 표준편차
    """
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(repeat):
        x = rng.uniform(a, b, n)
        estimates.append((b - a) * np.mean(func(x)))
    return float(np.mean(estimates)), float(np.std(estimates))


# ──────────────────────────────────────────────────────────────────────────────
# Quasi-Monte Carlo (Halton 수열)
# ──────────────────────────────────────────────────────────────────────────────

def _halton_sequence(n: int, base: int) -> np.ndarray:
    """
    Halton 수열 생성.
    base 진수에서 Van der Corput 수열을 구성한다.
    결과는 (0, 1) 범위의 균등하게 분산된 점들.
    """
    seq = np.zeros(n)
    for i in range(n):
        f, r = 1.0, 0.0
        k = i + 1   # 1부터 시작
        while k > 0:
            f /= base
            r += f * (k % base)
            k //= base
        seq[i] = r
    return seq


def _halton_nd(n: int, dim: int) -> np.ndarray:
    """
    dim차원 Halton 수열. 각 차원마다 다른 소수를 base로 사용.
    shape: (n, dim)
    """
    PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29,
              31, 37, 41, 43, 47, 53, 59, 61, 67, 71]
    if dim > len(PRIMES):
        raise ValueError(f"지원하는 최대 차원: {len(PRIMES)}")
    sequences = [_halton_sequence(n, PRIMES[d]) for d in range(dim)]
    return np.stack(sequences, axis=1)


def quasi_mc(func: Callable, a: float, b: float, n: int) -> float:
    """
    Quasi-Monte Carlo 적분 (1차원, Halton 수열)

    균등분포보다 공간을 더 고르게 채우는 저불일치(low-discrepancy) 수열을 사용.
    수렴 속도: O(N^{-1}) (로그 인자 무시) — MC의 O(N^{-1/2}) 보다 빠름
    단, 결정론적 수열이므로 같은 N이면 항상 같은 결과.
    """
    t = _halton_sequence(n, base=2)
    x = a + (b - a) * t
    return (b - a) * np.mean(func(x))


def quasi_mc_nd(func_nd: Callable, a: float, b: float,
                dim: int, n: int) -> float:
    """
    Quasi-Monte Carlo 적분 (다차원, Halton 수열)
    """
    T = _halton_nd(n, dim)
    X = a + (b - a) * T
    return (b - a) ** dim * np.mean(func_nd(X))


# ──────────────────────────────────────────────────────────────────────────────
# MCMC (Metropolis-Hastings)
# ──────────────────────────────────────────────────────────────────────────────

def mcmc_integrate(func: Callable, a: float, b: float,
                   n: int, burn_in: int = 1000,
                   proposal_std: Optional[float] = None,
                   seed: Optional[int] = None) -> float:
    """
    MCMC (Metropolis-Hastings) 를 이용한 1차원 적분.

    [0, 1]에서의 균등분포를 목표 분포로 삼아 표본을 생성한 뒤
    ∫_a^b f(x)dx ≈ (b-a) · (1/N) Σ f(Xᵢ) 로 추정한다.

    MC/QMC와 달리 표본이 독립적이지 않고 Markov Chain을 형성한다.
    → 자기상관이 존재하므로 유효 표본 수는 n보다 적다.

    Parameters
    ----------
    burn_in      : 초기 수렴 전 버릴 표본 수
    proposal_std : 제안 분포의 표준편차 (None이면 구간 길이의 20%)
    """
    rng = np.random.default_rng(seed)
    if proposal_std is None:
        proposal_std = (b - a) * 0.2

    # 현재 상태 초기화
    x_curr = rng.uniform(a, b)
    samples = []

    for _ in range(n + burn_in):
        # 제안 (가우시안 랜덤 워크)
        x_prop = x_curr + rng.normal(0, proposal_std)
        # [a,b] 범위 밖으로 나가면 기각 (반사 경계 없이 단순 기각)
        if a <= x_prop <= b:
            # Uniform 목표 분포이므로 항상 수락 (acceptance ratio = 1)
            x_curr = x_prop
        samples.append(x_curr)

    # burn-in 이후 표본만 사용
    samples = np.array(samples[burn_in:])
    return (b - a) * np.mean(func(samples))


def mcmc_integrate_nd(func_nd: Callable, a: float, b: float,
                      dim: int, n: int,
                      burn_in: int = 1000,
                      proposal_std: Optional[float] = None,
                      seed: Optional[int] = None) -> float:
    """
    MCMC (Metropolis-Hastings) 를 이용한 다차원 적분.
    """
    rng = np.random.default_rng(seed)
    if proposal_std is None:
        proposal_std = (b - a) * 0.2

    x_curr = rng.uniform(a, b, dim)
    samples = []

    for _ in range(n + burn_in):
        x_prop = x_curr + rng.normal(0, proposal_std, dim)
        if np.all(x_prop >= a) and np.all(x_prop <= b):
            x_curr = x_prop
        samples.append(x_curr.copy())

    samples = np.array(samples[burn_in:])  # shape: (n, dim)
    return (b - a) ** dim * np.mean(func_nd(samples))


def mcmc_stats(func: Callable, a: float, b: float,
               n: int, repeat: int = 30,
               burn_in: int = 1000,
               seed: Optional[int] = None
               ) -> Tuple[float, float]:
    """
    MCMC 를 repeat 회 반복하여 평균 추정값과 표준편차를 반환한다.
    """
    rng = np.random.default_rng(seed)
    estimates = []
    for i in range(repeat):
        est = mcmc_integrate(func, a, b, n,
                             burn_in=burn_in,
                             seed=int(rng.integers(0, 1_000_000)))
        estimates.append(est)
    return float(np.mean(estimates)), float(np.std(estimates))


# ──────────────────────────────────────────────────────────────────────────────
# 통합 인터페이스
# ──────────────────────────────────────────────────────────────────────────────

def integrate_mc_1d(method: str, func: Callable,
                    a: float, b: float, n: int,
                    seed: Optional[int] = None) -> float:
    """1차원 MC 계열 적분. method: 'monte_carlo'|'quasi_mc'|'mcmc'"""
    if method == "monte_carlo":
        return monte_carlo(func, a, b, n, seed=seed)
    elif method == "quasi_mc":
        return quasi_mc(func, a, b, n)
    elif method == "mcmc":
        return mcmc_integrate(func, a, b, n, seed=seed)
    else:
        raise ValueError(f"알 수 없는 방법: {method}")


def integrate_mc_nd(method: str, func_nd: Callable,
                    a: float, b: float,
                    dim: int, n: int,
                    seed: Optional[int] = None) -> float:
    """다차원 MC 계열 적분."""
    if method == "monte_carlo":
        return monte_carlo_nd(func_nd, a, b, dim, n, seed=seed)
    elif method == "quasi_mc":
        return quasi_mc_nd(func_nd, a, b, dim, n)
    elif method == "mcmc":
        return mcmc_integrate_nd(func_nd, a, b, dim, n, seed=seed)
    else:
        raise ValueError(f"알 수 없는 방법: {method}")
