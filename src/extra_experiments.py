import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    TABLES_DIR,
    FUNCTIONS_1D,
    QUADRATURE_N_LIST,
    MC_N_LIST,
    MC_REPEAT,
    QUADRATURE_METHODS,
)
from functions import get_function
from quadrature import integrate_1d
from monte_carlo import monte_carlo, quasi_mc


os.makedirs(TABLES_DIR, exist_ok=True)


def empirical_slope(n_values, error_values, tail=4):
    n_values = np.asarray(n_values, dtype=float)
    error_values = np.asarray(error_values, dtype=float)

    mask = np.isfinite(n_values) & np.isfinite(error_values) & (error_values > 0)
    n_values = n_values[mask]
    error_values = error_values[mask]

    if len(n_values) < 2:
        return np.nan

    n_values = n_values[-tail:]
    error_values = error_values[-tail:]

    slope, intercept = np.polyfit(np.log(n_values), np.log(error_values), 1)
    return slope


def expected_order(method):
    if method in ["midpoint", "trapezoidal"]:
        return -2.0
    if method == "simpson":
        return -4.0
    if method == "monte_carlo":
        return -0.5
    if method == "quasi_mc":
        return "대체로 -1 근처 가능, 함수에 따라 달라짐"
    if method == "gauss":
        return "매끄러운 함수에서 매우 빠름"
    return ""


def run_empirical_convergence():
    detail_rows = []
    summary_rows = []

    for func_name in FUNCTIONS_1D:
        info = get_function(func_name)
        func = info["func"]
        a, b = info["bounds"]
        exact = info["exact"](a, b)

        for method in QUADRATURE_METHODS:
            ns = []
            errs = []

            for n in QUADRATURE_N_LIST:
                try:
                    est = integrate_1d(method, func, a, b, n)
                    err = abs(est - exact)

                    ns.append(n)
                    errs.append(err)

                    detail_rows.append({
                        "function": func_name,
                        "method": method,
                        "n": n,
                        "estimate": est,
                        "exact": exact,
                        "abs_error": err,
                    })
                except Exception as e:
                    print(f"[경고] {func_name} {method} n={n}: {e}")

            slope = empirical_slope(ns, errs)

            summary_rows.append({
                "function": func_name,
                "method": method,
                "empirical_slope": slope,
                "expected_order": expected_order(method),
                "interpretation": interpret_slope(method, slope),
            })

        for method in ["monte_carlo", "quasi_mc"]:
            ns = []
            errs = []

            for n in MC_N_LIST:
                try:
                    if method == "monte_carlo":
                        one_errors = []
                        one_estimates = []

                        for r in range(MC_REPEAT):
                            est = monte_carlo(func, a, b, n, seed=1000 + r)
                            one_estimates.append(est)
                            one_errors.append(abs(est - exact))

                        est_mean = float(np.mean(one_estimates))
                        err_mean = float(np.mean(one_errors))
                        err_std = float(np.std(one_errors, ddof=1))

                    else:
                        est_mean = quasi_mc(func, a, b, n)
                        err_mean = abs(est_mean - exact)
                        err_std = 0.0

                    ns.append(n)
                    errs.append(err_mean)

                    detail_rows.append({
                        "function": func_name,
                        "method": method,
                        "n": n,
                        "estimate": est_mean,
                        "exact": exact,
                        "abs_error": err_mean,
                        "error_std": err_std,
                    })
                except Exception as e:
                    print(f"[경고] {func_name} {method} N={n}: {e}")

            slope = empirical_slope(ns, errs)

            summary_rows.append({
                "function": func_name,
                "method": method,
                "empirical_slope": slope,
                "expected_order": expected_order(method),
                "interpretation": interpret_slope(method, slope),
            })

    detail_df = pd.DataFrame(detail_rows)
    summary_df = pd.DataFrame(summary_rows)

    detail_path = os.path.join(TABLES_DIR, "extra_empirical_convergence_detail.csv")
    summary_path = os.path.join(TABLES_DIR, "extra_empirical_convergence_summary.csv")

    detail_df.to_csv(detail_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n[완료] 경험적 수렴률 실험")
    print(detail_path)
    print(summary_path)
    print(summary_df.to_string(index=False))


def interpret_slope(method, slope):
    if not np.isfinite(slope):
        return "오차가 0에 가까워지거나 계산 실패가 있어 기울기 계산이 어려움"

    if method in ["midpoint", "trapezoidal"]:
        if -2.5 <= slope <= -1.5:
            return "이론적 O(n^-2)와 대체로 일치"
        return "이론적 차수와 차이가 있음. 함수의 급격한 변화나 불연속 영향 가능"

    if method == "simpson":
        if -4.8 <= slope <= -3.2:
            return "이론적 O(n^-4)와 대체로 일치"
        return "Simpson의 고차 정확도가 약해짐. 매끄럽지 않거나 진동이 큰 함수일 가능성"

    if method == "monte_carlo":
        if -0.8 <= slope <= -0.2:
            return "MC의 O(N^-1/2) 경향과 대체로 일치"
        return "반복 수 부족 또는 함수 분산 영향 가능"

    if method == "quasi_mc":
        return "QMC는 함수와 점열 정렬에 민감하므로 기울기 자체보다 MC와의 비교가 중요"

    if method == "gauss":
        return "Gauss는 다항식 근사성이 좋은 함수에서 매우 빠르게 감소할 수 있음"

    return ""


def make_step_function(c):
    def step(x):
        return np.where(x < c, 0.0, 1.0)

    exact = 1.0 - c
    return step, exact


def run_step_location_sensitivity():
    c_values = [0.31, 0.37, 0.43, 0.50, 0.61, 0.73]
    n_values = [16, 32, 64, 128, 256, 512]
    methods = ["midpoint", "trapezoidal", "simpson", "gauss", "monte_carlo", "quasi_mc"]

    rows = []

    for c in c_values:
        func, exact = make_step_function(c)
        a, b = 0.0, 1.0

        for method in methods:
            for n in n_values:
                try:
                    if method in QUADRATURE_METHODS:
                        est = integrate_1d(method, func, a, b, n)
                        err = abs(est - exact)
                        std_est = 0.0

                    elif method == "monte_carlo":
                        estimates = [
                            monte_carlo(func, a, b, n, seed=2000 + r)
                            for r in range(100)
                        ]
                        est = float(np.mean(estimates))
                        err = abs(est - exact)
                        std_est = float(np.std(estimates, ddof=1))

                    elif method == "quasi_mc":
                        est = quasi_mc(func, a, b, n)
                        err = abs(est - exact)
                        std_est = 0.0

                    rows.append({
                        "jump_location_c": c,
                        "method": method,
                        "n": n,
                        "estimate": est,
                        "exact": exact,
                        "abs_error": err,
                        "std_estimate": std_est,
                    })

                except Exception as e:
                    print(f"[경고] step c={c} {method} n={n}: {e}")

    df = pd.DataFrame(rows)
    path = os.path.join(TABLES_DIR, "extra_step_location_sensitivity.csv")
    df.to_csv(path, index=False)

    print("\n[완료] step 함수 불연속점 위치 민감도 실험")
    print(path)


def run_mc_confidence_intervals():
    func_names = ["sin", "sin10x", "gaussian_peak", "runge", "step", "steep_sigmoid"]
    n_values = [100, 500, 1000, 5000, 10000, 50000]
    repeat = 200

    rows = []

    for func_name in func_names:
        info = get_function(func_name)
        func = info["func"]
        a, b = info["bounds"]
        exact = info["exact"](a, b)

        for n in n_values:
            estimates = [
                monte_carlo(func, a, b, n, seed=3000 + r)
                for r in range(repeat)
            ]

            estimates = np.asarray(estimates)
            mean_est = float(np.mean(estimates))
            std_est = float(np.std(estimates, ddof=1))

            ci_low = mean_est - 1.96 * std_est
            ci_high = mean_est + 1.96 * std_est
            contains_exact = ci_low <= exact <= ci_high

            rows.append({
                "function": func_name,
                "n": n,
                "repeat": repeat,
                "mean_estimate": mean_est,
                "std_estimate": std_est,
                "ci_low_for_single_run": ci_low,
                "ci_high_for_single_run": ci_high,
                "ci_width": ci_high - ci_low,
                "exact": exact,
                "abs_error_of_mean": abs(mean_est - exact),
                "contains_exact": contains_exact,
            })

    df = pd.DataFrame(rows)
    path = os.path.join(TABLES_DIR, "extra_mc_confidence_intervals.csv")
    df.to_csv(path, index=False)

    print("\n[완료] Monte Carlo 신뢰구간 실험")
    print(path)


def mcmc_samples_uniform(a, b, n, burn_in=1000, proposal_std=None, seed=None):
    rng = np.random.default_rng(seed)

    if proposal_std is None:
        proposal_std = 0.2 * (b - a)

    x = rng.uniform(a, b)
    samples = []
    accepted = 0
    total = n + burn_in

    for i in range(total):
        proposal = x + rng.normal(0.0, proposal_std)

        if a <= proposal <= b:
            x = proposal
            accepted += 1

        if i >= burn_in:
            samples.append(x)

    samples = np.asarray(samples)
    acceptance_rate = accepted / total
    return samples, acceptance_rate


def autocorrelation(x, max_lag=100):
    x = np.asarray(x)
    x = x - np.mean(x)
    denom = np.dot(x, x)

    if denom == 0:
        return np.zeros(max_lag)

    acf = []
    for lag in range(1, max_lag + 1):
        acf.append(np.dot(x[:-lag], x[lag:]) / denom)

    return np.asarray(acf)


def effective_sample_size(samples, max_lag=100):
    acf = autocorrelation(samples, max_lag=max_lag)

    usable = []
    for v in acf:
        if v <= 0:
            break
        usable.append(v)

    tau = 1.0 + 2.0 * np.sum(usable)
    ess = len(samples) / tau

    return float(ess), float(tau)


def run_mcmc_diagnostics():
    func_names = ["sin", "runge", "steep_sigmoid"]
    n = 20000
    burn_in = 2000
    proposal_fracs = [0.02, 0.05, 0.10, 0.20, 0.50, 1.00]

    rows = []

    for func_name in func_names:
        info = get_function(func_name)
        func = info["func"]
        a, b = info["bounds"]
        exact = info["exact"](a, b)

        for frac in proposal_fracs:
            proposal_std = frac * (b - a)

            samples, acc_rate = mcmc_samples_uniform(
                a, b, n=n, burn_in=burn_in,
                proposal_std=proposal_std,
                seed=4000
            )

            estimate = (b - a) * np.mean(func(samples))
            err = abs(estimate - exact)
            ess, tau = effective_sample_size(samples, max_lag=200)

            rows.append({
                "function": func_name,
                "n": n,
                "burn_in": burn_in,
                "proposal_std_fraction": frac,
                "proposal_std": proposal_std,
                "estimate": estimate,
                "exact": exact,
                "abs_error": err,
                "acceptance_rate": acc_rate,
                "effective_sample_size": ess,
                "integrated_autocorr_time": tau,
            })

    df = pd.DataFrame(rows)
    path = os.path.join(TABLES_DIR, "extra_mcmc_diagnostics.csv")
    df.to_csv(path, index=False)

    print("\n[완료] MCMC 진단 실험")
    print(path)


def main():
    run_empirical_convergence()
    run_step_location_sensitivity()
    run_mc_confidence_intervals()
    run_mcmc_diagnostics()


if __name__ == "__main__":
    main()