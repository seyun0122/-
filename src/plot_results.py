"""
plot_results.py
---------------
실험 결과를 시각화하는 함수 모음.

생성되는 그래프:
  1. plot_convergence_1d()   : 1차원 오차 수렴 곡선 (log-log)
  2. plot_mc_stability()     : MC 계열의 추정값 분포 (boxplot)
  3. plot_highdim_error()    : 차원별 오차 비교 (방법별)
  4. plot_highdim_time()     : 차원별 계산 시간 비교
  5. plot_function_shapes()  : 테스트 함수 형태 시각화
  6. plot_all()              : 위 모든 그래프 일괄 생성
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (FIGURES_DIR, FIGURE_DPI, FIGURE_FORMAT,
                    FUNCTIONS_1D, FUNCTIONS_HD,
                    QUADRATURE_METHODS, MC_METHODS,
                    TABLES_DIR)
from functions import get_function

# 한글 폰트 설정 (OS별 자동 감지)
import platform
import matplotlib.font_manager as _fm

if platform.system() == "Windows":
    matplotlib.rcParams["font.family"] = "Malgun Gothic"
elif platform.system() == "Darwin":  # macOS
    matplotlib.rcParams["font.family"] = "AppleGothic"
else:                                 # Linux
    try:
        _fm.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
        matplotlib.rcParams["font.family"] = "NanumGothic"
    except Exception:
        pass
matplotlib.rcParams["axes.unicode_minus"] = False


def _log_fmt(x, pos):
    """log축 눈금을 1e-03 형태로 표시 (unicode minus 문제 회피)"""
    if x <= 0:
        return ""
    exp = int(round(np.log10(x)))
    return f"1e{exp:+d}"


# 방법별 색상/스타일 팔레트
METHOD_STYLE = {
    "midpoint"    : {"color": "#2196F3", "ls": "-",  "marker": "o", "label": "Midpoint"},
    "trapezoidal" : {"color": "#4CAF50", "ls": "--", "marker": "s", "label": "Trapezoidal"},
    "simpson"     : {"color": "#FF9800", "ls": "-.", "marker": "^", "label": "Simpson"},
    "gauss"       : {"color": "#9C27B0", "ls": ":",  "marker": "D", "label": "Gauss"},
    "monte_carlo" : {"color": "#F44336", "ls": "-",  "marker": "o", "label": "Monte Carlo"},
    "quasi_mc"    : {"color": "#00BCD4", "ls": "--", "marker": "s", "label": "Quasi-MC"},
    "mcmc"        : {"color": "#FF5722", "ls": "-.", "marker": "^", "label": "MCMC"},
}


def _savefig(fig, name: str) -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, f"{name}.{FIGURE_FORMAT}")
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"  저장: {path}")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# 1. 1차원 오차 수렴 곡선
# ──────────────────────────────────────────────────────────────────────────────

def plot_convergence_1d(func_name: str) -> None:
    """
    격자 기반 vs MC 계열의 오차 수렴 곡선을 log-log 스케일로 그린다.
    이론적 수렴률 기준선도 함께 표시한다.
    """
    quad_path = os.path.join(TABLES_DIR, f"{func_name}_quadrature.csv")
    mc_path   = os.path.join(TABLES_DIR, f"{func_name}_mc.csv")
    if not os.path.exists(quad_path) or not os.path.exists(mc_path):
        print(f"  [경고] 데이터 없음: {func_name} — experiments_1d.py 먼저 실행")
        return

    quad_df = pd.read_csv(quad_path)
    mc_df   = pd.read_csv(mc_path)
    info    = get_function(func_name)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"오차 수렴 곡선 — {info['label']}", fontsize=14)

    # ── 격자 기반 ────────────────────────────────────────────────────────────
    ax = axes[0]
    ax.set_title("격자 기반 방법", fontsize=12)
    for method in QUADRATURE_METHODS:
        sub = quad_df[quad_df["method"] == method].copy()
        sub = sub[sub["abs_error"] > 0]
        if sub.empty:
            continue
        s = METHOD_STYLE[method]
        ax.loglog(sub["n"], sub["abs_error"],
                  color=s["color"], ls=s["ls"],
                  marker=s["marker"], ms=5, label=s["label"])
    n_ref = np.array([10, 1000], dtype=float)
    ax.loglog(n_ref, 1e-1 * n_ref**(-2), "k--", alpha=0.4, lw=1, label=r"$O(n^{-2})$")
    ax.loglog(n_ref, 1e-1 * n_ref**(-4), "k:",  alpha=0.4, lw=1, label=r"$O(n^{-4})$")
    ax.set_xlabel("분할 수 n")
    ax.set_ylabel("절대 오차 |E|")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(_log_fmt))
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    # ── MC 계열 ──────────────────────────────────────────────────────────────
    ax = axes[1]
    ax.set_title("Monte Carlo 계열 방법", fontsize=12)
    for method in MC_METHODS:
        sub = mc_df[mc_df["method"] == method].copy()
        sub = sub[sub["mean_abs_error"] > 0]
        if sub.empty:
            continue
        s = METHOD_STYLE[method]
        ax.loglog(sub["n"], sub["mean_abs_error"],
                  color=s["color"], ls=s["ls"],
                  marker=s["marker"], ms=5, label=s["label"])
        if method in ("monte_carlo", "mcmc") and "std_estimate" in sub.columns:
            ax.fill_between(sub["n"],
                            sub["mean_abs_error"] - sub["std_estimate"],
                            sub["mean_abs_error"] + sub["std_estimate"],
                            color=s["color"], alpha=0.15)
    N_ref = np.array([10, 100_000], dtype=float)
    ax.loglog(N_ref, 0.5 * N_ref**(-0.5), "k--", alpha=0.4, lw=1,
              label=r"$O(N^{-1/2})$")
    ax.loglog(N_ref, 0.5 * N_ref**(-1),   "k:",  alpha=0.4, lw=1,
              label=r"$O(N^{-1})$")
    ax.set_xlabel("표본 수 N")
    ax.set_ylabel("평균 절대 오차")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(_log_fmt))
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    _savefig(fig, f"convergence_1d_{func_name}")


# ──────────────────────────────────────────────────────────────────────────────
# 2. MC 안정성
# ──────────────────────────────────────────────────────────────────────────────

def plot_mc_stability(func_name: str) -> None:
    """
    MC, MCMC 의 반복 추정값 표준편차를 N별로 비교하는 그래프.
    """
    mc_path = os.path.join(TABLES_DIR, f"{func_name}_mc.csv")
    if not os.path.exists(mc_path):
        print(f"  [경고] 데이터 없음: {func_name}")
        return

    mc_df = pd.read_csv(mc_path)
    info  = get_function(func_name)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_title(f"MC 계열 추정값 표준편차 — {info['label']}", fontsize=13)

    for method in ["monte_carlo", "mcmc"]:
        sub = mc_df[mc_df["method"] == method].copy()
        if sub.empty or "std_estimate" not in sub.columns:
            continue
        s = METHOD_STYLE[method]
        ax.semilogy(sub["n"], sub["std_estimate"],
                    color=s["color"], ls=s["ls"],
                    marker=s["marker"], ms=5, label=s["label"])

    ax.set_xlabel("표본 수 N")
    ax.set_ylabel("추정값 표준편차")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(_log_fmt))
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    _savefig(fig, f"mc_stability_{func_name}")


# ──────────────────────────────────────────────────────────────────────────────
# 3. 고차원 오차 비교
# ──────────────────────────────────────────────────────────────────────────────

def plot_highdim_error(func_name: str) -> None:
    """
    차원이 증가함에 따른 각 방법의 절대 오차 변화.
    """
    path = os.path.join(TABLES_DIR, f"highdim_{func_name}.csv")
    if not os.path.exists(path):
        print(f"  [경고] 데이터 없음: highdim_{func_name}")
        return

    df   = pd.read_csv(path)
    info = get_function(func_name)
    all_methods = QUADRATURE_METHODS + MC_METHODS

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_title(f"차원별 절대 오차 — {info['label']}", fontsize=13)

    for method in all_methods:
        sub = df[df["method"] == method].dropna(subset=["abs_error"])
        if sub.empty:
            continue
        s = METHOD_STYLE[method]
        ax.semilogy(sub["dim"], sub["abs_error"],
                    color=s["color"], ls=s["ls"],
                    marker=s["marker"], ms=6, label=s["label"])

    ax.set_xlabel("차원 d")
    ax.set_ylabel("절대 오차 |E|")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(_log_fmt))
    ax.set_xticks(df["dim"].unique())
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    _savefig(fig, f"highdim_error_{func_name}")


# ──────────────────────────────────────────────────────────────────────────────
# 4. 고차원 계산 시간 비교
# ──────────────────────────────────────────────────────────────────────────────

def plot_highdim_time(func_name: str) -> None:
    """
    차원이 증가함에 따른 계산 시간 비교.
    """
    path = os.path.join(TABLES_DIR, f"highdim_{func_name}.csv")
    if not os.path.exists(path):
        return

    df   = pd.read_csv(path)
    info = get_function(func_name)
    all_methods = QUADRATURE_METHODS + MC_METHODS

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_title(f"차원별 계산 시간 — {info['label']}", fontsize=13)

    for method in all_methods:
        sub = df[df["method"] == method].dropna(subset=["time_sec"])
        if sub.empty:
            continue
        s = METHOD_STYLE[method]
        ax.semilogy(sub["dim"], sub["time_sec"],
                    color=s["color"], ls=s["ls"],
                    marker=s["marker"], ms=6, label=s["label"])

    ax.set_xlabel("차원 d")
    ax.set_ylabel("계산 시간 (초)")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(_log_fmt))
    ax.set_xticks(df["dim"].unique())
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    _savefig(fig, f"highdim_time_{func_name}")


# ──────────────────────────────────────────────────────────────────────────────
# 5. 테스트 함수 형태 시각화
# ──────────────────────────────────────────────────────────────────────────────

def plot_function_shapes() -> None:
    """
    1차원 테스트 함수의 형태를 한 그림에 나란히 그린다.
    """
    fig, axes = plt.subplots(1, len(FUNCTIONS_1D),
                             figsize=(5 * len(FUNCTIONS_1D), 4))
    if len(FUNCTIONS_1D) == 1:
        axes = [axes]

    fig.suptitle("테스트 함수 형태", fontsize=14)

    for ax, name in zip(axes, FUNCTIONS_1D):
        info = get_function(name)
        a, b = info["bounds"]
        x    = np.linspace(a, b, 500)
        y    = info["func"](x)
        ax.plot(x, y, lw=2, color="#1565C0")
        ax.set_title(info["label"], fontsize=11)
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.grid(True, alpha=0.3)
        exact = info["exact"](a, b)
        ax.fill_between(x, 0, y, alpha=0.15, color="#42A5F5")
        ax.text(0.05, 0.95, f"참값 = {exact:.4f}",
                transform=ax.transAxes, fontsize=9,
                va="top", bbox=dict(boxstyle="round", fc="white", alpha=0.7))

    plt.tight_layout()
    _savefig(fig, "function_shapes")


# ──────────────────────────────────────────────────────────────────────────────
# 6. 일괄 생성
# ──────────────────────────────────────────────────────────────────────────────

def plot_all(verbose: bool = True) -> None:
    """모든 그래프를 일괄 생성한다."""
    if verbose:
        print("\n[그래프 생성 중...]")

    plot_function_shapes()

    for func_name in FUNCTIONS_1D:
        plot_convergence_1d(func_name)
        plot_mc_stability(func_name)

    for func_name in FUNCTIONS_HD:
        plot_highdim_error(func_name)
        plot_highdim_time(func_name)

    if verbose:
        print(f"\n✅ 그래프 생성 완료. 저장 위치: {FIGURES_DIR}")


if __name__ == "__main__":
    plot_all(verbose=True)
