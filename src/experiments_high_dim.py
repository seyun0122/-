"""
experiments_high_dim.py
-----------------------
고차원 함수에 대한 수치적분 실험을 수행한다.

실험 내용:
  1. 차원 d를 늘려가며 각 방법의 오차와 계산 시간 측정
  2. 격자 기반 방법의 차원별 계산 횟수 (n^d) 확인 → 차원의 저주 시각화
  3. MC 계열의 차원 불변성 확인

결과는 pandas DataFrame → CSV 로 저장된다.
"""

import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (HIGH_DIM_LIST, HIGH_DIM_QUAD_N, HIGH_DIM_MC_N,
                    TABLES_DIR, FUNCTIONS_HD,
                    QUADRATURE_METHODS, MC_METHODS)
from functions import get_function
from quadrature import integrate_nd
from monte_carlo import integrate_mc_nd


def run_highdim_experiment(func_name: str,
                           seed: int = 42,
                           verbose: bool = True) -> pd.DataFrame:
    """
    단일 고차원 함수에 대해 차원별 × 방법별 오차/시간 실험.

    Returns
    -------
    DataFrame with columns:
      method, dim, n_or_N, num_points, estimate,
      exact, abs_error, rel_error, time_sec
    """
    info = get_function(func_name)
    func_nd  = info["func_nd"]
    exact_fn = info["exact_nd"]
    a, b     = info["bounds"]

    rows = []

    # ── 격자 기반 방법 ────────────────────────────────────────────────────────
    for method in QUADRATURE_METHODS:
        for dim in HIGH_DIM_LIST:
            n = HIGH_DIM_QUAD_N[dim]
            num_points = (n + 1) ** dim   # Trapezoidal/Simpson 기준 상한

            if verbose:
                print(f"  [{method:12s}] dim={dim:2d}  n={n:3d}  "
                      f"points≈{num_points:.2e} ... ", end="", flush=True)
            try:
                t0  = time.perf_counter()
                est = integrate_nd(method, func_nd, a, b, dim, n)
                t1  = time.perf_counter()
                exact = exact_fn(a, b, dim)
                err   = abs(est - exact)
                rel   = err / abs(exact) if exact != 0 else np.nan

                if verbose:
                    print(f"err={err:.3e}  ({t1-t0:.3f}s)")
                rows.append({
                    "method"    : method,
                    "dim"       : dim,
                    "n_or_N"    : n,
                    "num_points": num_points,
                    "estimate"  : est,
                    "exact"     : exact,
                    "abs_error" : err,
                    "rel_error" : rel,
                    "time_sec"  : t1 - t0,
                })
            except Exception as e:
                if verbose:
                    print(f"실패: {e}")
                rows.append({
                    "method"    : method,
                    "dim"       : dim,
                    "n_or_N"    : n,
                    "num_points": num_points,
                    "estimate"  : np.nan,
                    "exact"     : exact_fn(a, b, dim),
                    "abs_error" : np.nan,
                    "rel_error" : np.nan,
                    "time_sec"  : np.nan,
                })

    # ── Monte Carlo 계열 ──────────────────────────────────────────────────────
    rng = np.random.default_rng(seed)
    for method in MC_METHODS:
        for dim in HIGH_DIM_LIST:
            n = HIGH_DIM_MC_N
            if verbose:
                print(f"  [{method:12s}] dim={dim:2d}  N={n:>7d} ... ",
                      end="", flush=True)
            try:
                t0  = time.perf_counter()
                est = integrate_mc_nd(method, func_nd, a, b, dim, n,
                                      seed=int(rng.integers(0, 1_000_000)))
                t1  = time.perf_counter()
                exact = exact_fn(a, b, dim)
                err   = abs(est - exact)
                rel   = err / abs(exact) if exact != 0 else np.nan

                if verbose:
                    print(f"err={err:.3e}  ({t1-t0:.3f}s)")
                rows.append({
                    "method"    : method,
                    "dim"       : dim,
                    "n_or_N"    : n,
                    "num_points": n,
                    "estimate"  : est,
                    "exact"     : exact,
                    "abs_error" : err,
                    "rel_error" : rel,
                    "time_sec"  : t1 - t0,
                })
            except Exception as e:
                if verbose:
                    print(f"실패: {e}")

    return pd.DataFrame(rows)


def curse_of_dimensionality_table() -> pd.DataFrame:
    """
    이론적 계산 횟수 n^d 를 정리한 표를 반환한다 (차원의 저주 시각화용).
    """
    rows = []
    for dim in HIGH_DIM_LIST:
        n = HIGH_DIM_QUAD_N[dim]
        row = {"dim": dim, "n_per_axis": n}
        for method in QUADRATURE_METHODS:
            # Gauss는 n점, Trapezoidal/Simpson은 n+1점
            pts = n ** dim if method == "gauss" else (n + 1) ** dim
            row[f"{method}_points"] = pts
        row["mc_points"] = HIGH_DIM_MC_N
        rows.append(row)
    return pd.DataFrame(rows)


def run_all_highdim(verbose: bool = True) -> dict:
    """
    모든 고차원 실험을 실행하고 결과를 딕셔너리로 반환한다.
    """
    os.makedirs(TABLES_DIR, exist_ok=True)
    results = {}

    # 차원의 저주 테이블
    cod_df = curse_of_dimensionality_table()
    results["curse_of_dimensionality"] = cod_df
    cod_df.to_csv(os.path.join(TABLES_DIR, "curse_of_dimensionality.csv"),
                  index=False)
    if verbose:
        print("\n[차원의 저주 — 이론적 계산 횟수]")
        print(cod_df.to_string(index=False))

    # 함수별 고차원 실험
    for func_name in FUNCTIONS_HD:
        if verbose:
            print(f"\n[고차원 실험] 함수: {func_name}")
        df = run_highdim_experiment(func_name, verbose=verbose)
        results[func_name] = df
        df.to_csv(os.path.join(TABLES_DIR, f"highdim_{func_name}.csv"),
                  index=False)

    if verbose:
        print(f"\n✅ 고차원 실험 완료. 결과 저장: {TABLES_DIR}")

    return results


if __name__ == "__main__":
    run_all_highdim(verbose=True)
