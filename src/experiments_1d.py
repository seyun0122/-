"""
experiments_1d.py
-----------------
1차원 함수에 대한 수치적분 실험을 수행한다.

실험 내용:
  1. 격자 기반 방법 (Midpoint, Trapezoidal, Simpson, Gauss)
     - 분할 수 n을 늘려가며 오차 측정
  2. Monte Carlo 계열 (MC, QMC, MCMC)
     - 표본 수 N을 늘려가며 오차 측정
     - 같은 N으로 repeat 회 반복 → 평균 오차, 표준편차 기록
  3. 완만도 분석 결과와 함께 정리

결과는 pandas DataFrame → CSV 로 저장된다.
"""

import os
import sys
import numpy as np
import pandas as pd

# 상위 디렉토리의 src를 import 경로에 추가
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (QUADRATURE_N_LIST, MC_N_LIST, MC_REPEAT,
                    TABLES_DIR, FUNCTIONS_1D,
                    QUADRATURE_METHODS, MC_METHODS)
from functions import get_function
from quadrature import integrate_1d
from monte_carlo import integrate_mc_1d, monte_carlo_stats, mcmc_stats
from smoothness import analyze as smoothness_analyze


def run_quadrature_1d(func_name: str) -> pd.DataFrame:
    """
    격자 기반 방법의 1차원 오차 실험.

    Returns
    -------
    DataFrame with columns:
      method, n, estimate, exact, abs_error, rel_error
    """
    info   = get_function(func_name)
    func   = info["func"]
    a, b   = info["bounds"]
    exact_fn = info["exact"]

    rows = []
    for method in QUADRATURE_METHODS:
        for n in QUADRATURE_N_LIST:
            try:
                est   = integrate_1d(method, func, a, b, n)
                exact = exact_fn(a, b)
                err   = abs(est - exact)
                rel   = err / abs(exact) if exact != 0 else np.nan
                rows.append({
                    "method"   : method,
                    "n"        : n,
                    "estimate" : est,
                    "exact"    : exact,
                    "abs_error": err,
                    "rel_error": rel,
                })
            except Exception as e:
                print(f"  [경고] {method} n={n}: {e}")

    return pd.DataFrame(rows)


def run_mc_1d(func_name: str, seed: int = 42) -> pd.DataFrame:
    """
    Monte Carlo 계열의 1차원 오차 실험 (반복 포함).

    Returns
    -------
    DataFrame with columns:
      method, n, mean_estimate, std_estimate, exact,
      mean_abs_error, rel_error
    """
    info   = get_function(func_name)
    func   = info["func"]
    a, b   = info["bounds"]
    exact  = info["exact"](a, b)

    rows = []
    for method in MC_METHODS:
        for n in MC_N_LIST:
            try:
                if method == "monte_carlo":
                    mean_est, std_est = monte_carlo_stats(
                        func, a, b, n, repeat=MC_REPEAT, seed=seed)
                elif method == "quasi_mc":
                    # QMC는 결정론적이므로 repeat 무의미 → std=0
                    from monte_carlo import quasi_mc
                    est = quasi_mc(func, a, b, n)
                    mean_est, std_est = est, 0.0
                elif method == "mcmc":
                    mean_est, std_est = mcmc_stats(
                        func, a, b, n, repeat=MC_REPEAT, seed=seed)
                else:
                    continue

                err = abs(mean_est - exact)
                rel = err / abs(exact) if exact != 0 else np.nan
                rows.append({
                    "method"         : method,
                    "n"              : n,
                    "mean_estimate"  : mean_est,
                    "std_estimate"   : std_est,
                    "exact"          : exact,
                    "mean_abs_error" : err,
                    "rel_error"      : rel,
                })
            except Exception as e:
                print(f"  [경고] {method} n={n}: {e}")

    return pd.DataFrame(rows)


def run_smoothness_report(func_names: list) -> pd.DataFrame:
    """
    테스트 함수별 완만도 분석 결과를 DataFrame으로 반환.
    """
    rows = []
    for name in func_names:
        info = get_function(name)
        a, b = info["bounds"]
        r = smoothness_analyze(info["func"], a, b, name=name)
        rows.append(r)
    return pd.DataFrame(rows)


def run_all_1d(verbose: bool = True) -> dict:
    """
    모든 1차원 실험을 실행하고 결과를 딕셔너리로 반환한다.
    각 결과는 CSV로도 저장된다.

    Returns
    -------
    {
      "smoothness"          : DataFrame,
      "<func>_quadrature"   : DataFrame,
      "<func>_mc"           : DataFrame,
      ...
    }
    """
    os.makedirs(TABLES_DIR, exist_ok=True)
    results = {}

    # 완만도 분석
    if verbose:
        print("\n[1/3] 완만도 분석 중...")
    smooth_df = run_smoothness_report(FUNCTIONS_1D)
    results["smoothness"] = smooth_df
    smooth_df.to_csv(os.path.join(TABLES_DIR, "smoothness.csv"), index=False)
    if verbose:
        print(smooth_df.to_string(index=False))

    # 함수별 실험
    for func_name in FUNCTIONS_1D:
        if verbose:
            print(f"\n[실험] 함수: {func_name}")

        # 격자 기반
        if verbose:
            print(f"  격자 기반 방법 실행 중...")
        quad_df = run_quadrature_1d(func_name)
        key = f"{func_name}_quadrature"
        results[key] = quad_df
        quad_df.to_csv(os.path.join(TABLES_DIR, f"{key}.csv"), index=False)

        # MC 계열
        if verbose:
            print(f"  Monte Carlo 계열 실행 중 (repeat={MC_REPEAT})...")
        mc_df = run_mc_1d(func_name)
        key = f"{func_name}_mc"
        results[key] = mc_df
        mc_df.to_csv(os.path.join(TABLES_DIR, f"{key}.csv"), index=False)

    if verbose:
        print(f"\n✅ 1차원 실험 완료. 결과 저장: {TABLES_DIR}")

    return results


if __name__ == "__main__":
    run_all_1d(verbose=True)
