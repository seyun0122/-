"""
main.py
-------
전체 실험 파이프라인의 진입점.

사용법:
  python main.py                  # 전체 실험 + 그래프
  python main.py --mode 1d        # 1차원 실험만
  python main.py --mode highdim   # 고차원 실험만
  python main.py --mode plot      # 그래프만 재생성
  python main.py --mode check     # 각 방법의 단일 테스트 (빠른 검증)
"""

import argparse
import sys
import os

# src 폴더를 import 경로에 추가
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


def mode_check():
    """각 근사법이 올바르게 작동하는지 간단히 확인한다."""
    import numpy as np
    from functions import get_function
    from quadrature import integrate_1d
    from monte_carlo import integrate_mc_1d

    print("\n" + "="*60)
    print("  빠른 검증 (sin(x), [0,π], 참값=2.0)")
    print("="*60)

    info  = get_function("sin")
    func  = info["func"]
    a, b  = info["bounds"]
    exact = info["exact"](a, b)

    print(f"  참값: {exact:.6f}\n")

    # 격자 기반
    for method in ["midpoint", "trapezoidal", "simpson", "gauss"]:
        est = integrate_1d(method, func, a, b, n=16)
        print(f"  {method:12s}  n=16  →  {est:.6f}  (오차: {abs(est-exact):.2e})")

    print()

    # MC 계열
    for method in ["monte_carlo", "quasi_mc", "mcmc"]:
        est = integrate_mc_1d(method, func, a, b, n=10_000, seed=42)
        print(f"  {method:12s}  N=10000 → {est:.6f}  (오차: {abs(est-exact):.2e})")

    print("\n✅ 검증 완료\n")


def mode_1d():
    from experiments_1d import run_all_1d
    run_all_1d(verbose=True)


def mode_highdim():
    from experiments_high_dim import run_all_highdim
    run_all_highdim(verbose=True)


def mode_plot():
    from plot_results import plot_all
    plot_all(verbose=True)


def mode_all():
    mode_1d()
    mode_highdim()
    mode_plot()


def main():
    parser = argparse.ArgumentParser(
        description="수치적분 비교 실험 — 미적분학I 모둠프로젝트"
    )
    parser.add_argument(
        "--mode",
        choices=["all", "1d", "highdim", "plot", "check"],
        default="all",
        help="실행 모드 (기본값: all)",
    )
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  수치적분 비교 프로젝트")
    print("  팀원: 김세윤 (24023), 정현욱 (24100)")
    print("="*60)

    if args.mode == "all":
        mode_all()
    elif args.mode == "1d":
        mode_1d()
    elif args.mode == "highdim":
        mode_highdim()
    elif args.mode == "plot":
        mode_plot()
    elif args.mode == "check":
        mode_check()


if __name__ == "__main__":
    main()
